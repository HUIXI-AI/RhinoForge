#!/usr/bin/env python3
"""Serve LightNav tracking on R1 with the upstream WebSocket protocol."""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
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


class TrackingSession:
    def __init__(self, client_id, video_size, history_frames):
        self.client_id = client_id
        self.video_size = video_size
        self.frames = deque(maxlen=history_frames + 1)
        self.reset("")

    @property
    def _buffer_len(self):
        return len(self.frames)

    def reset(self, instruction):
        from lightnav.inference.vit_cache import VitTubeletCache

        self.frames.clear()
        self.observed = 0
        self.instruction = instruction
        self.vision_cache = VitTubeletCache(
            max_entries=inference.benchmark.VISION_CACHE_ENTRIES, store_device="cpu",
        )

    def observe(self, rgb):
        from lightnav.inference.frame_preprocessing import rgb_frame_to_model_tensor

        self.frames.append(rgb_frame_to_model_tensor(rgb, self.video_size))
        self.observed += 1


class TrackingService:
    def __init__(self, model, processor, data_processor, bundle, lm_cache, decode, history_frames):
        self.model = model
        self.processor = processor
        self.data_processor = data_processor
        self.bundle = bundle
        self.lm_cache = lm_cache
        self.decode = decode
        self.history_frames = history_frames
        self.bundle.slowfast_tiers = None
        self.graph_cache = model.model.language_model._rpu_text_graph_cache

    def make_session(self, client_id=None):
        return TrackingSession(client_id, tuple(self.bundle.video_size), self.history_frames)

    async def predict(self, session):
        import torch

        # The device model and KV cache are shared. Run a request synchronously
        # on the server loop so a second session cannot enter it mid-inference.
        started = time.perf_counter()
        frames = torch.stack(tuple(session.frames))
        if session.observed <= self.history_frames + 1:
            self.graph_cache.clear()
        row = inference.benchmark._run_request(
            self.model, self.processor, self.data_processor, self.bundle,
            session.vision_cache, frames, len(frames) - 1, 0, session.instruction,
            self.lm_cache, first_frame_id=session.observed - len(frames),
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
    with inference.open_model(args.checkpoint, True, args.vision_acc32,
                              text_acc32=args.text_acc32) as (model, lm_cache):
        service = TrackingService(
            model, processor, data_processor, bundle, lm_cache, decode, args.history_frames,
        )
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
    args = parser.parse_args(argv)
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
