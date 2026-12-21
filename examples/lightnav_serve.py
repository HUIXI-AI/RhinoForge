#!/usr/bin/env python3
"""Serve LightNav tracking on R1 with the upstream WebSocket protocol."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path
import signal
import sys
import time

if __package__:
    from . import lightnav_inference as inference
else:
    import lightnav_inference as inference


TEXT_GRAPH_ARENAS = 32
VISION_GRAPH_ARENAS = 4


class TrackingSession:
    def __init__(self, client_id, video_size, history_frames):
        self.client_id = client_id
        self.video_size = video_size
        self.capacity = history_frames + 1
        self.reset("")

    @property
    def _buffer_len(self):
        return min(self.observed, self.capacity)

    @property
    def frames(self):
        if self._storage is None:
            raise RuntimeError("tracking requires at least one observation")
        start = (self.observed - self._buffer_len) % self.capacity
        return self._storage[start:start + self._buffer_len]

    def reset(self, instruction):
        from lightnav.inference.vit_cache import VitTubeletCache

        self._storage = None
        self.observed = 0
        self.online_template = {}
        self.instruction = instruction
        self.vision_cache = VitTubeletCache(
            max_entries=inference.benchmark.VISION_CACHE_ENTRIES, store_device="cpu",
        )

    def observe(self, rgb):
        from lightnav.inference.frame_preprocessing import rgb_frame_to_model_tensor

        frame = rgb_frame_to_model_tensor(rgb, self.video_size)
        if self._storage is None:
            self._storage = frame.new_empty((2 * self.capacity - 1, *frame.shape))
        index = self.observed % self.capacity
        self._storage[index].copy_(frame)
        # Mirroring keeps the chronological window contiguous across wraparound.
        if index < self.capacity - 1:
            self._storage[index + self.capacity].copy_(frame)
        self.observed += 1


class TrackingService:
    def __init__(self, model, processor, data_processor, bundle, lm_cache, decode, history_frames,
                 *, reuse_episode_graphs=False, optimize_startup_vision=False):
        self.model = model
        self.processor = processor
        self.data_processor = data_processor
        self.bundle = bundle
        self.lm_cache = lm_cache
        self.decode = decode
        self.history_frames = history_frames
        self.reuse_episode_graphs = reuse_episode_graphs
        self.optimize_startup_vision = optimize_startup_vision
        self.bundle.slowfast_tiers = None
        self.graph_cache = model.model.language_model._rpu_text_graph_cache

    def make_session(self, client_id=None):
        return TrackingSession(client_id, tuple(self.bundle.video_size), self.history_frames)

    def prepare_startup_graphs(self, instructions):
        elapsed_ms = 0.0
        text_limit = min(self.graph_cache.max_entries(), TEXT_GRAPH_ARENAS)
        for instruction in dict.fromkeys(instructions):
            elapsed_ms += inference.prepare_episode_graphs(
                self.model, self.processor, self.data_processor, self.bundle,
                instruction, self.lm_cache, startup_frames=self.history_frames + 1,
                clear_text_graphs=False,
            )
            if self.graph_cache.size() + inference.benchmark.OUTPUT_TOKENS > text_limit:
                raise RuntimeError(
                    "LightNav startup Graphs exceed the online cache budget. Supply fewer warmup instructions."
                )
        return elapsed_ms

    async def predict(self, session):
        # The device model and KV cache are shared. Run a request synchronously
        # on the server loop so a second session cannot enter it mid-inference.
        started = time.perf_counter()
        frames = session.frames
        if self.reuse_episode_graphs:
            text_limit = min(self.graph_cache.max_entries(), TEXT_GRAPH_ARENAS)
            # A request can capture one prefill graph and one graph per decode step.
            if self.graph_cache.size() + inference.benchmark.OUTPUT_TOKENS > text_limit:
                logging.info("Clearing the LightNav text graph cache to make room for the next request")
                self.graph_cache.clear()
        elif session.observed <= self.history_frames + 1:
            self.graph_cache.clear()
        vision_options = {}
        if self.optimize_startup_vision and session.observed <= self.history_frames + 1:
            # The next growing window needs a duplicate of the first frame in this pair.
            vision_options["prefetch_first"] = (
                session.observed in (4, 6, 8) and session.observed <= self.history_frames
            )
            vision_options["split_vision_misses"] = True
        if self.history_frames == 9 and session.observed > self.history_frames:
            vision_options["online_template"] = session.online_template
        row = inference.benchmark._run_request(
            self.model, self.processor, self.data_processor, self.bundle,
            session.vision_cache, frames, len(frames) - 1, 0, session.instruction,
            self.lm_cache, first_frame_id=session.observed - len(frames), **vision_options,
        )
        timings = {key.removesuffix("_ms"): value for key, value in row.items() if key.endswith("_ms")}
        timings["frame_total"] = (time.perf_counter() - started) * 1000
        return self.decode(row["token_ids"], timings)


async def serve(args):
    from lightnav.serving.ws_server import make_handler
    from websockets import serve as websocket_serve

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    os.environ["RPU_LIGHTNAV_CONSTRAINED_HEAD"] = "1"
    processor, data_processor, bundle = inference.load_processor(args.checkpoint)
    bundle.recompute_vision = args.recompute_vision
    bundle.stable_vision_cache = args.stable_vision_cache
    bundle.bf16_logits = args.bf16_logits
    decode = inference.tracking_decoder(args.checkpoint, processor.tokenizer, bundle.predict_horizon)
    if args.reuse_episode_graphs:
        inference.reserve_episode_graph_arenas(TEXT_GRAPH_ARENAS + VISION_GRAPH_ARENAS)
    with inference.open_model(args.checkpoint, True, args.vision_acc32,
                              text_acc32=args.text_acc32) as (model, lm_cache):
        service = TrackingService(
            model, processor, data_processor, bundle, lm_cache, decode, args.history_frames,
            reuse_episode_graphs=args.reuse_episode_graphs,
            optimize_startup_vision=args.optimize_startup_vision,
        )
        if args.warmup_instruction:
            warmup_ms = service.prepare_startup_graphs(args.warmup_instruction)
            logging.info("Prepared LightNav startup Graphs in %.1f ms", warmup_ms)
        async with websocket_serve(make_handler(service), args.host, args.port, max_size=64 * 1024 * 1024):
            print(f"LightNav R1 READY ws://{args.host}:{args.port}", flush=True)
            await stop.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lightnav-source", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--history-frames", default=9, type=int, choices=range(10), metavar="0..9")
    parser.add_argument("--vision-acc32", action="store_true", help="use FP32 accumulation in Vision linear layers")
    parser.add_argument("--text-acc32", action="store_true", help="use FP32 accumulation in Text linear layers")
    parser.add_argument("--bf16-logits", action="store_true", help="round logits to BF16 before greedy selection")
    parser.add_argument("--recompute-vision", action="store_true", help="run Vision on the whole current window in one request")
    parser.add_argument("--stable-vision-cache", action="store_true", help="cache FP16 DeepStack features before GELU")
    parser.add_argument("--reuse-episode-graphs", action="store_true", help="retain text graphs across episode resets")
    parser.add_argument("--warmup-instruction", action="append", default=[],
                        help="prepare startup Graphs for a known instruction before listening; repeat as needed")
    parser.add_argument("--optimize-startup-vision", action="store_true",
                        help="prefetch startup tubelets and replay single-tubelet Vision graphs")
    args = parser.parse_args(argv)
    if args.warmup_instruction and not args.reuse_episode_graphs:
        parser.error("--warmup-instruction requires --reuse-episode-graphs")
    if args.optimize_startup_vision and args.recompute_vision:
        parser.error("--optimize-startup-vision requires the Vision cache")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    source = args.lightnav_source.expanduser().resolve() / "src"
    if not (args.checkpoint / "action_tokenizer/manifest.json").is_file():
        parser.error("--checkpoint must include the RVQ action_tokenizer")
    if not (source / "lightnav/serving/ws_server.py").is_file():
        parser.error("--lightnav-source must include the upstream tracking server")
    sys.path.insert(0, str(source))
    logging.basicConfig(level=logging.INFO)
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
