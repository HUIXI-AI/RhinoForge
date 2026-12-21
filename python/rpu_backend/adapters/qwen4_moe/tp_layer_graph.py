"""TP8 prompt, greedy and multi-row verification graphs with explicit state ownership."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch

from .sparse_kv_cache import DEVICE_INDEX_START, CompactKV, DeviceKV, prompt_alignment
from .checkpoint_weights import BASE, pack_gdn


def layer_name(i):
    return "mtp.layers.0" if i == 40 else BASE + f"layers.{i}"


def attention_layers(w):
    yield from range(3, 40, 4)
    if getattr(w, "fused_draft", False):
        yield 40


def install(model):
    w = model.w
    if w.stack_ready:
        return
    from .expert_dispatch import _prepare
    from .text_model import phases

    if model._rope_tables is None:
        model._rope_tables = tuple(
            t.view(2064, 32).half().to("rpu") for t in phases(torch.arange(2064))
        )

    def hc(p):
        if w.packed_stack:
            norm = 1 + w.param(p + ".hc_norm.weight").view(4, 2048)
            return [norm.half().to("rpu")]
        norm, down, up, inject = w.hc_weights(p, False)
        padded = torch.zeros(8, 16, 8192, dtype=torch.float16)
        padded[:, :4] = inject.T
        return [norm.half().to("rpu"), down, up, w.prepare(padded.flatten(0, 1), "fp16")[0]]

    experts = getattr(w, "w8_expert_layers", ())
    if experts and (not w.packed_stack or getattr(w, "fused_draft", False)):
        raise ValueError("W8 experts require the installed greedy target stack")
    layers = []
    projections = []
    for i in range(41 if getattr(w, "fused_draft", False) else 40):
        p = layer_name(i)
        if i == 40 or i % 4 == 3:
            a = p + ".self_attn"
            fn = w.attention_aux if w.packed_stack else w.attention_weights
            mixer = fn(a, model._rope_tables)
        else:
            fn = w.gdn_aux if w.packed_stack else w.mixer_weights
            mixer = fn(p + ".linear_attn")
        mlp = p + ".mlp"
        key = mlp + ".experts"
        if i in experts:
            from ...quant.qwen4_w8_experts import pack_expert_layer

            if key in w.cache:
                raise ValueError("W8 expert layer already has cached weights")
            w.release_sources()
            bank = pack_expert_layer(w.expert_fp8_source, i)
            w.cache[key] = tuple(bank[k].to("rpu") for k in ("gu", "gs", "down", "ds"))
            del bank
        elif key not in w.cache:
            w.release_sources()
            w.cache[key] = _prepare(w, key)
        shared = []
        if w.packed_stack:
            projections.append(projection_rows(w, i))
        else:
            name = mlp + ".shared_expert."
            gu, _ = w.joint_parts(torch.empty(1, 2048), (name + "gate_proj", name + "up_proj"))
            shared = [gu[0], w.dense_parts(name + "down_proj")[0][0]]
        scalar = w.param(mlp + ".shared_expert_gate.weight").expand(128, -1)
        router = w.param(mlp + ".gate.weight")
        if w.compact_gates:
            combined = torch.cat((router.view(8, 32, 2048), scalar.reshape(8, 16, 2048)), dim=1)
            routing, gate = w.prepare(combined.flatten(0, 1), "w8")
        else:
            routing = w.prepare(router, "fp16")[0]
            gate = w.prepare(scalar, "fp16")[0]
        layers.append(
            [
                *mixer,
                *hc(p + ".attn_hyper_connection"),
                *hc(p + ".mlp_hyper_connection"),
                routing,
                *shared,
                gate,
                *w.cache[key],
            ]
        )
    ids = torch.arange(256, dtype=torch.float16).to("rpu")
    if w.packed_stack:
        # Bit zero selects layer 3 for attention and layer 0 for experts.
        # A uniform W8 stack uses its native QKV layout and no overrides.
        mask = sum(1 << (i // 4) for i in w.w8_attention_layers)
        if experts:
            expert_mask = sum(1 << i for i in experts)
            w.graph.install_w8_experts(layers, ids, projections, mask, expert_mask)
        elif mask:
            w.graph.install_mixed_attention(layers, ids, projections, mask)
        else:
            w.graph.install_sharded_stack(layers, ids, projections)
        if getattr(w, "fused_draft", False):
            w.graph.install_draft_fc(
                w.dense_parts("mtp.fc_embedding")[0][0], w.dense_parts("mtp.fc_hidden")[0][0]
            )
        w.w8_ready = True
    else:
        w.graph.install_stack(layers, ids)
    w.stack_ready = True
    w.release_sources()


def run(model, x, state, position, first, count, snapshots=None):
    install(model)
    rows = len(x) if snapshots is not None else 1
    banks, keys = [], []
    for i in range(first, first + count):
        name = layer_name(i)
        if i == 40 or i % 4 == 3:
            p = name + ".self_attn"
            if (
                position >= 2051
                or count in (19, 20)
                or (
                    position >= 1
                    and model.limit > 2051
                    and model.w.sparse_kv
                    and model.w.rpu_selection
                )
            ):
                if position >= 8192:
                    kv = CompactKV.reserve_index(
                        state.get(p), position, model.limit, rows=rows, graph=model.w.graph
                    )
                else:
                    importer = (
                        model.w.graph if i == 40 else None
                    )
                    kv = DeviceKV.reserve_index(
                        state.get(p),
                        position,
                        model.limit,
                        rows=rows,
                        preallocate=i == 40,
                        graph=importer,
                    )
                banks.extend((kv.arena.keys, kv.arena.values, kv.arena.raw, kv.arena.pool))
            else:
                kv = DeviceKV.reserve(state.get(p), position)
                banks.extend((kv.arena.keys, kv.arena.values))
            state[p] = kv
        else:
            p = name + ".linear_attn"
            value = state[p]
            banks.append(pack_gdn(*value).to("rpu") if isinstance(value, tuple) else value)
            keys.append(p)
    y, *updated = model.w.graph.stack(x.reshape(rows, -1), first, count, position, banks)
    if snapshots is not None:
        for j, key in enumerate(keys):
            snapshots[key] = updated[j * rows : (j + 1) * rows]
    state.update(zip(keys, updated[rows - 1 :: rows], strict=True))
    return y.view(rows, 4, 2048)


def apply_ple(model, x, ple, state):
    if not isinstance(ple, torch.Tensor):
        ple, state["ids"] = ple.result()
    return model.ple(x, ple.float(), BASE + "layers.1.ple", state)


def verification_groups(rows):
    # Two rows need fewer kernels per layer and fit a larger single-segment graph.
    if rows == 2:
        return ((1, 19), (20, 20))
    return ((1, 7), (8, 8), (16, 8), (24, 8), (32, 8))


def verify(model, x, ple, state, pos, snapshots):
    if getattr(model.w, "w8_expert_layers", ()):
        raise ValueError("W8 experts require greedy target execution without verification")
    install_chunk(model)
    install_selection(model)
    position = int(pos[0])
    x = run(model, x, state, position, 0, 1, snapshots)
    x = apply_ple(model, x, ple, state)
    for first, count in verification_groups(len(x)):
        x = run(model, x, state, position, first, count, snapshots)
    return x


def commit_rows(model, previous, state, snapshots, block, used):
    """Discard only the unexposed speculative suffix. Never advance an old view."""
    size = len(block)
    if not (
        size in (2, 4)
        and 1 <= used <= size
        and len(snapshots) == 30
        and all(len(v) == size for v in snapshots.values())
    ):
        raise ValueError("invalid Qwen4 verification commit")
    if used == size:
        return state
    state = dict(state)
    end = previous["position"] + used
    for key, rows in snapshots.items():
        state[key] = rows[used - 1]
    for i in range(3, 40, 4):
        p = BASE + f"layers.{i}.self_attn"
        kv = state[p]
        if kv.arena.used != kv.length or kv.length != previous["position"] + size:
            raise ValueError("speculative page was consumed by another branch")
        kv.arena.used = end
        visible = type(kv)(kv.arena, end)
        visible.device_index = True
        state[p] = visible
    key = BASE + "layers.1.ple"
    state[key] = torch.cat((previous[key][used:], state[key][-size:][:used]))
    _, state["ids"] = model.table.indices(block[:used], previous["ids"])
    state["position"] = end
    return state


def local_gdn(w, p):
    q, k, v = w.raw(p + "in_proj_qkv.weight").split((2048, 2048, 4096))
    z = w.raw(p + "in_proj_z.weight")
    ab = torch.zeros(8, 64, 2048, dtype=q.dtype)
    ab[:, :4] = w.raw(p + "in_proj_a.weight").view(8, 4, 2048)
    ab[:, 16:20] = w.raw(p + "in_proj_b.weight").view(8, 4, 2048)
    return torch.cat([a.reshape(8, -1, 2048) for a in (q, k, v, z, ab)], dim=1).flatten(0, 1)


def shard_mix_up(weight):
    # Co-locate the same 256 columns of all four HC streams on each rank.
    return weight.view(4, 8, 256, 256).transpose(0, 1).reshape(8192, 256)


def compact_branches(w, layer):
    # Gate rows are replicated, so the only communication in the first
    # projection is the 32-wide bottleneck on each TP rank.
    out = []
    precision = "w4" if w.branch_w4 else "w8"
    for side in ("attn", "mlp"):
        p = layer + side + "_hyper_connection."
        down = w.raw(p + "input_mix_weight_down.weight").reshape(8, 32, 8192)
        gate = torch.zeros(8, 32 if w.branch_w4 else 16, 8192, dtype=down.dtype)
        gate[:, :4] = w.raw(p + "block_inject_weight.weight")
        out.extend(
            w.prepare(torch.cat((down, gate), dim=1).flatten(0, 1).float().mul_(0.25), precision)
        )
        out.extend(w.prepare(shard_mix_up(w.raw(p + "input_mix_weight_up.weight")), precision))
    p = layer + "mlp.shared_expert."
    gu = torch.cat([w.raw(p + k + "_proj.weight") for k in ("gate", "up")])
    out.extend(w.prepare(gu, precision))
    out.extend(w.prepare(w.raw(p + "down_proj.weight"), precision))
    return out


def projection_rows(w, i):
    # Only QKV and O use this override. The shared-KV row order, gates,
    # shared experts and the fast GDN path follow the base stack layout.
    precision = "w4" if w.stack_w4 and i not in w.w8_attention_layers else "w8"
    p = layer_name(i) + "."
    if i == 40 or i % 4 == 3:
        p += "self_attn."
        names = ("q_proj", "k_proj", "v_proj")
        proj = "o_proj"
    else:
        p += "linear_attn."
        names = ("in_proj_qkv", "in_proj_z")
        proj = "out_proj"
    if w.packed_stack:
        share = w.stack_w4
        if share and i % 4 == 3:
            rows = index_qkv(w, p, share=True)
        else:
            rows = index_qkv(w, p) if i == 40 or i % 4 == 3 else local_gdn(w, p)
    else:
        rows = torch.cat([w.raw(p + k + ".weight") for k in names])
    parts = [*w.prepare(rows, precision), *w.prepare(w.raw(p + proj + ".weight"), precision)]
    if i % 4 == 3 and not w.packed_stack:
        # The legacy single-row path and indexed attention need distinct layouts.
        parts.extend(w.prepare(index_qkv(w, p), precision))
    if w.packed_stack:
        parts.extend(compact_branches(w, layer_name(i) + "."))
        if i == 40 and share:
            # Only K0,V0,K1,V1 survive draft prefill and cache correction.
            # One of each four identical KV slices supplies the G32 rows.
            kv = rows.reshape(2, 4, 1536, 2048)[:, 0, 1024:]
            parts.extend(w.prepare(kv.reshape(1024, 2048), precision))
    return parts


def install_w8(model):
    """Packed stacks install all projections in one transaction."""
    w = model.w
    if w.w8_ready:
        return
    install(model)
    if w.packed_stack:
        return
    layers = []
    for i in range(40):
        layers.append(projection_rows(w, i))
        w.release_sources()
    w.graph.install_w8(layers)
    w.w8_ready = True


def decode(model, x, ple, state, pos):
    if model.w.stack_w8 or model.w.stack_w4:
        install_w8(model)
    position = int(pos[0])
    x = run(model, x, state, position, 0, 1)
    x = apply_ple(model, x, ple, state)
    if model.w.rpu_selection and (
        2051 <= position < 8192 or (model.w.sparse_kv and model.limit > 2051)
    ):
        install_selection(model)
        # Keep both captures below the runtime segment budget. A monolithic
        # indexed graph is split internally and rebuilds queues on each replay.
        x = run(model, x, state, position, 1, 19)
        return run(model, x, state, position, 20, 20)
    if model.limit <= 2051:
        return run(model, x, state, position, 1, 39)
    for i in range(3, 40, 4):
        first = max(1, i - 3)
        x = run(model, x, state, position, first, i - first)
        if model.w.device_qsa:
            x = indexed(model, x, state, pos, i)
        else:
            x = model.layer(x, BASE + f"layers.{i}", True, state, pos)
    return x


def install_chunk(model):
    w = model.w
    if w.packed_stack:
        install_w8(model)
    if w.chunk_ready:
        return
    install(model)
    projections = []
    # Packed prefill and decode consume the same rank-local QKVZ table.
    if not w.packed_stack:
        for i in range(40):
            if i % 4 == 3:
                continue
            p = BASE + f"layers.{i}.linear_attn."
            q, k, v = w.raw(p + "in_proj_qkv.weight").split((2048, 2048, 4096))
            z = w.raw(p + "in_proj_z.weight")
            shards = torch.cat([a.reshape(8, -1, 2048) for a in (q, k, v, z)], dim=1)
            projections.append(w.prepare(shards.flatten(0, 1), "fp16")[0])
            w.release_sources()
    # The sort kernel carries token indices as raw unsigned 16-bit payloads.
    ids = torch.arange(256, dtype=torch.float16).repeat(128, 1)
    tokens = torch.arange(128, dtype=torch.int16)[:, None].repeat(1, 8).view(torch.float16)
    ones = torch.ones(64, 64, dtype=torch.float16)
    w.graph.install_chunk(
        projections, ids.to("rpu"), tokens.to("rpu"), ones.tril().to("rpu"), ones.tril(-1).to("rpu")
    )
    w.cache["zero_gdn"] = torch.zeros(8, 69632, dtype=torch.float16).to("rpu")
    if w.wide_prefill:
        # The output head is shared by draft and target. Account for weight
        # conversion during model loading, never in the first prompt block.
        w.dense_parts("lm_head")
        w.hc_weights(BASE + "hyper_connection_mixer", True)
        names = tuple(BASE + "layers.1.ple." + name for name in ("key_proj", "value_proj"))
        if w.packed_stack:
            w.joint_parts(torch.empty(1, 2048), names)
        else:
            for name in names:
                w.dense_parts(name)
        w.release_sources()
    w.chunk_ready = True


def prefill_banks(w, state, keys):
    banks = []
    for key in keys:
        value = state.get(key, w.cache["zero_gdn"])
        banks.append(pack_gdn(*value).to("rpu") if isinstance(value, tuple) else value)
    return banks


def chunk(model, x, state, first, count, *, valid=None):
    w = model.w
    install_chunk(model)
    keys = [BASE + f"layers.{i}.linear_attn" for i in range(first, first + count) if i % 4 != 3]
    banks = prefill_banks(w, state, keys)
    # Window embedding rows start with four equal residual streams. Transfer
    # the single copy only when the view itself proves that identity.
    broadcast = (
        first == 0
        and count == 1
        and x.shape == (128, 4, 2048)
        and x.stride(1) == 0
        and x.device.type == "cpu"
    )
    x = x[:, 0] if broadcast else x.reshape(len(x), 8192)
    if len(x) == 128 and x.device.type == "cpu":
        x = x.half().contiguous().to("rpu")
    if valid is None:
        y, *updated = w.graph.chunk(x, first, count, banks)
    else:
        y, *updated = w.graph.chunk_tail(x, first, count, banks, valid)
    state.update(zip(keys, updated, strict=True))
    return y.view(len(x), 4, 2048)


def _read_block(x):
    if x.device.type == "cpu":
        return x
    return torch.ops.rpu.qwen4_prefill_read(x.reshape(len(x), 8192)).view_as(x)


def prefill(model, x, ple, state, pos):
    short = (
        len(x) == 64
        and model.w.packed_stack
        and model.w.device_qsa
        and not model.w.qsa_decode_only
        and model.limit > 2051
        and int(pos[0]) % 16 == 0
        and int(pos[0]) + 64 <= 8192
    )
    if short:
        x = x.half().contiguous().to("rpu")
    x = _read_block(chunk(model, x, state, 0, 1))
    x = apply_ple(model, x, ple, state)
    if short:
        x = x.half().contiguous().to("rpu")
    for i in range(3, 40, 4):
        first = max(1, i - 3)
        x = chunk(model, x, state, first, i - first)
        if (
            model.w.device_qsa
            and not model.w.qsa_decode_only
            and int(pos[0]) % prompt_alignment(int(pos[0]), model.wide_limit) == 0
            and (model.limit > 2051 or len(x) == 128)
        ):
            x = indexed(model, x, state, pos, i)
            continue
        p = BASE + f"layers.{i}"
        u, alpha = model.hc(x, p + ".attn_hyper_connection")
        x = x + model.attention(u, p + ".self_attn", state, pos)[:, None] * alpha
        x = chunk(model, x, state, i, 1)
    return _read_block(x)


def prefill_tail(model, x, ple, state, start):
    """Keep padding inside matrix multiplies and commit the live prefix to each cache."""
    valid = len(x)
    tile = 64 if valid <= 64 else 128
    pos = torch.arange(start, start + tile)
    resident = start + tile <= 8192

    def stage(value):
        missing = tile - len(value)
        padded = torch.nn.functional.pad(value, (0, 0, 0, 0, 0, missing))
        return padded.half().contiguous().to("rpu") if resident else padded

    streams = _read_block(chunk(model, stage(x), state, 0, 1, valid=valid))
    pieces = [apply_ple(model, streams[off:min(valid, off + 64)], ple[off:off + 64], state)
              for off in range(0, valid, 64)]
    streams = stage(pieces[0] if len(pieces) == 1 else torch.cat(pieces))
    for layer in range(3, 40, 4):
        first = max(layer - 3, 1)
        recurrent = chunk(model, streams, state, first, layer - first, valid=valid)
        if tile == 64:
            streams = indexed(model, recurrent, state, pos, layer, valid=valid)
            continue
        # Independent 64-row attention tiles preserve its accumulation order.
        # The right tile starts in its own allocation for the DMA binding.
        left = indexed(model, recurrent[:64], state, pos[:64], layer)
        right = indexed(model, recurrent[64:].clone(), state, pos[64:], layer, valid=valid-64)
        streams = torch.cat((left, right))
    return _read_block(streams)[:valid].clone()


def device_prompt(w, position):
    # Below this point the worker can overlap FP32 selection with the
    # preceding block. Longer prompts amortize a separate striped graph.
    return w.sparse_kv and w.rpu_selection and position >= DEVICE_INDEX_START


def _merge_blocks(w, start, length):
    width = w.merge_rows // 128
    if not width or (start % 128 and start < 2048 < start + length):
        return 0
    packed = w.packed_stack and w.stack_w4 and w.branch_w4 and w.compact_gates
    return width if packed else 0


def _merge_group(model, blocks, state, i, j, width, following):
    if getattr(model, "capture_folded_inputs", False):
        model.w.graph.boundary_offset(128 * j)
    stop = min(len(blocks), j + width)
    n = stop - j
    if n == 1:
        residual = chunk(model, blocks[j], state, i, 1)
        if following:
            residual = chunk(model, residual, state, i + 1, 3)
        blocks[j] = residual
        return
    batch = [residual.view(128, 8192) for residual in blocks[j:stop]]
    banks = prefill_banks(model.w, state, following)
    merged = model.w.graph.merged_window(batch, i, banks)
    state.update(zip(following, merged[n:], strict=True))
    blocks[j:stop] = [residual.view(128, 4, 2048) for residual in merged[:n]]


def prefill_window(model, tokens, state, start, keep_hidden, keep_last=False):
    """Advance 128-row blocks in layer order, keeping each causal state on one worker."""
    width = 128
    count = (len(tokens) + width - 1) // width
    weights = model.w
    install_chunk(model)
    install_index(model)
    graph = weights.graph
    ple_key = BASE + "layers.1.ple"
    for field in ("norm_key", "norm_query", "norm_conv", "conv1d"):
        weights.param(f"{ple_key}.{field}.weight")
    merge = _merge_blocks(weights, start, len(tokens)) if count > 1 else 0
    positions = [torch.arange(start+n*width, start+(n+1)*width) for n in range(count)]
    blocks = []
    prepared = {}
    early = [BASE + f"layers.{layer}.linear_attn" for layer in (1, 2)]

    def flush_group(index, layer, banks):
        end = index + 1
        if merge and (end % merge == 0 or end == count):
            _merge_group(model, blocks, state, layer, index // merge * merge, merge, banks)

    def first_layers(future):
        index = len(blocks)
        streams = future.result()
        # A single last block goes through the ordinary two-layer graph.
        group_count = min(merge, count - index // merge * merge) if merge else 1
        if group_count == 1:
            blocks.append(chunk(model, streams, state, 1, 2))
        else:
            blocks.append(streams.contiguous().to("rpu"))
            flush_group(index, 1, early)

    @torch.inference_mode()
    def mix(streams, key, value):
        return model.ple_mix(streams, key, value, ple_key, state).half()

    @torch.inference_mode()
    def select(index, name, pos, end, history, predecessor):
        if device_prompt(weights, end - len(pos)):
            return model.prompt_index(index, name, pos)
        if predecessor is not None:
            history = predecessor.result()[:2]
        compact = weights.sparse_kv and end > 8192
        return model.index_mask(index, name, pos, end, history, additive=not compact, compact=compact)

    history = state.get("ids", model.table.initial)

    def read_tile(index):
        start_row = index * width
        previous = tokens[start_row-2:start_row] if index else history
        return model.table.schedule(tokens[start_row:start_row+width], previous)

    with ThreadPoolExecutor(1, thread_name_prefix="qwen4-prompt") as worker:
        depth = min(count, getattr(model.table, "prefetch_tiles", 1))
        lookups = deque(read_tile(index) for index in range(depth))
        mix_job = None
        for index in range(count):
            begin, end = index * width, (index+1) * width
            emb = model.input_rows(torch.tensor(tokens[begin:end]), start + begin)
            streams = _read_block(chunk(model, emb[:, None].expand(-1, 4, -1), state, 0, 1))
            features, state["ids"] = lookups.popleft().result()
            if index + depth < count:
                lookups.append(read_tile(index + depth))
            key, value = weights.projections(features, ple_key+".key_proj", ple_key+".value_proj")
            next_mix = worker.submit(mix, streams, key, value)
            if mix_job is not None:
                first_layers(mix_job)
            mix_job = next_mix
        first_layers(mix_job)

        for layer in range(3, 40, 4):
            name = BASE + f"layers.{layer}.self_attn"
            indexer = name + ".indexer."
            banks = [BASE + f"layers.{i}.linear_attn" for i in range(layer+1, min(layer+4, 40))]
            dense_blocks = min(len(tokens), max(0, 2048-start)) // width
            past = state.get(name)
            history = None
            if past is not None and not device_prompt(weights, start):
                history = past.index_history() if isinstance(past, DeviceKV) else past[2:4]
            if start == 0 and past is None:
                importer = graph
                state[name] = DeviceKV._start_window(len(tokens), model.limit, graph=importer)

            def attention(index, kv, sparse, keep):
                if getattr(model, "capture_folded_inputs", False):
                    graph.boundary_offset(128 * index)
                matrix = blocks[index].view(width, 8192)
                args = kv.arena.keys, kv.arena.values, kv.length-width, layer
                retained = None
                if merge:
                    result, *extra = graph.window_attention(matrix, sparse, *args, keep)
                    if keep:
                        retained = extra[0]
                elif banks:
                    carry = prefill_banks(weights, state, banks)
                    result, *extra = graph.window_block(matrix, sparse, *args, keep, carry)
                    n = len(banks)
                    state.update(zip(banks, extra[:n], strict=True))
                    if sparse:
                        prepared[index] = extra[n:]
                    if keep:
                        retained = extra[n]
                elif sparse:
                    result = graph.indexed(matrix, *sparse, *args)
                else:
                    result, *extra = graph.causal_block(matrix, *args, keep)
                    if keep:
                        retained = extra[0]
                blocks[index] = result.view(width, 4, 2048)
                state[name] = kv
                flush_group(index, layer, banks)
                return retained

            def finish(work):
                index, saved, kv, job = work
                selected = job.result()
                if kv.device_index:
                    mask = graph.prompt_groups(*selected, kv.arena.pool, kv.length-width)
                else:
                    kv.tail, kv.pool, _, mask = selected
                attention(index, kv, [saved, mask], False)

            raw = []
            ahead = {}
            last_job = pending = None
            for index, pos in enumerate(positions):
                position = start + width * index
                end = position + width
                if end <= 2048:
                    kv = DeviceKV.reserve(state.get(name), position, rows=width, limit=model.limit)
                    keep = model.limit > 2051
                    result = attention(index, kv, [], keep)
                    if keep:
                        raw.append(result)
                        if index+1 == dense_blocks:
                            kv.tail, kv.pool = model.pool_index(torch.cat(raw), indexer, kv.length, history)
                            history = kv.index_history()
                            raw.clear()
                    continue
                if position < 2048:
                    result = indexed(model, blocks[index], state, pos, layer)
                    history = state[name].index_history()
                    blocks[index] = chunk(model, result, state, layer+1, len(banks)) if banks else result
                    continue

                # In a merged window the next two groups can compute their
                # indices before the current group finishes its expert GEMM.
                if merge:
                    for j in range(index+len(ahead), min(count, index+2*merge)):
                        query, saved = graph.index_rows(blocks[j].view(width, 8192), layer)
                        last_job = worker.submit(select, query, indexer, positions[j], start+(j+1)*width, history, last_job)
                        ahead[j] = saved, last_job
                    saved, job = ahead.pop(index)
                else:
                    query, saved = (graph.index_rows(blocks[index].view(width, 8192), layer)
                                   if layer == 3 else prepared.pop(index))
                    prior = pending[-1] if pending is not None else None
                    job = worker.submit(select, query, indexer, pos, end, history, prior)
                if pending is not None:
                    finish(pending)
                if device_prompt(weights, position):
                    kv = CompactKV.reserve_index(state[name], position, model.limit, rows=width, graph=graph)
                elif weights.sparse_kv and end > 8192:
                    kv = CompactKV.reserve(state[name], position, rows=width, limit=model.limit, graph=graph)
                else:
                    kv = DeviceKV.reserve(state[name], position, rows=width, limit=model.limit)
                pending = index, saved, kv, job
            if pending is not None:
                finish(pending)
    output = []
    for index, block in enumerate(blocks):
        if keep_hidden or (keep_last and index == count-1):
            value = _read_block(block)
            valid = torch.isfinite(value).all()
            output.append(value)
        else:
            valid = torch.ops.rpu.qwen4_prompt_finite(block)
        if not valid:
            raise FloatingPointError("nonfinite Qwen4 output")
    return output


def index_qkv(w, p, *, share=False):
    q, g = w.raw(p + "q_proj.weight").reshape(8, 2, 512, 2048).chunk(2, dim=2)
    k, v = [w.raw(p + t + "_proj.weight").reshape(2, 256, 2048) for t in "kv"]
    # Each GQA group of four ranks owns K_lo, K_hi, V_lo, V_hi.
    if share:
        kv = torch.stack((k, v), dim=1).reshape(8, 128, 2048)
    else:
        kv = torch.cat((k, v), dim=1).repeat_interleave(4, dim=0)
    local = torch.cat((q.reshape(8, 512, 2048), g.reshape(8, 512, 2048), kv), dim=1)
    return local.flatten(0, 1)


def install_index(model):
    w = model.w
    if w.index_ready:
        return
    from .text_model import phases

    if w.packed_stack:
        install_w8(model)
    else:
        install(model)
    projections = []
    keys = []
    history = []
    for i in attention_layers(w):
        p = layer_name(i) + ".self_attn."
        if not w.packed_stack:
            projections.append(w.prepare(index_qkv(w, p), "fp16")[0])
        rows = w.raw(p + "indexer.index_qk_proj.weight").half()
        if w.compact_gates:
            # TP8 can use 80 columns per rank. During dense attention only
            # the 16 key columns per rank contribute to later queries.
            keys.extend(w.prepare(rows, "w8"))
            history.extend(w.prepare(rows[512:], "w8"))
        else:
            keys.append(w.prepare(torch.nn.functional.pad(rows, (0, 0, 0, 384)), "fp16")[0])
        w.release_sources()
    capacity = max(32768, model.limit)
    tables = [t.view(capacity, 32).half().to("rpu") for t in phases(torch.arange(capacity))]
    w.graph.install_index(projections, keys + history, *tables)
    w.index_ready = True


def install_selection(model):
    w = model.w
    if w.selection_ready:
        return
    install_index(model)
    norms = []
    for i in attention_layers(w):
        p = layer_name(i) + ".self_attn.indexer."
        gamma = torch.cat([w.param(p + t + "_layernorm.weight") for t in "qk"])
        norms.append((1 + gamma).half().to("rpu"))
    ids = torch.arange(2048, dtype=torch.int16).view(torch.float16)
    w.graph.install_selection(norms, ids.to("rpu"))
    w.selection_ready = True
    w.release_sources()


def additive_mask(pos, length, selected, mask):
    pitch = (length + 15) // 16 * 16
    additive = torch.full((len(pos), pitch), -torch.inf, dtype=torch.float16)
    if selected is not None:
        additive[0, selected] = 0
    elif mask is None:
        additive[:, :length] = 0
    else:
        additive[:, :length].masked_fill_(mask, 0)
    return additive


def commit_tail(kv, index, position, valid):
    # A complete block may include hidden padding. Keep only fully live
    # groups, and save the raw suffix for the next causal pool update.
    end = position + valid
    kv.length = kv.arena.used = end
    residue = end % 4
    raw = index[valid - residue : valid, -128:].contiguous()
    if kv.device_index:
        if residue:
            off = end - residue - kv.arena.raw_start
            kv.arena.raw[off : off + residue].copy_(raw.half())
    else:
        kv.tail = raw.clone()
        kv.pool = kv.pool[: end // 4]


def indexed(model, x, state, pos, i, *, valid=None):
    install_index(model)
    position = int(pos[0])
    length = position + len(pos)
    p = BASE + f"layers.{i}.self_attn"
    past = state.get(p)
    if len(pos) > 1 and device_prompt(model.w, position):
        kv = CompactKV.reserve_index(
            past, position, model.limit, rows=len(pos), graph=model.w.graph
        )
        x = x.reshape(len(pos), 8192)
        index, saved = model.w.graph.index_rows(x, i)
        grouped = model.prompt_index(index, p + ".indexer.", pos)
        groups = model.w.graph.prompt_groups(*grouped, kv.arena.pool, position)
        y = model.w.graph.indexed(x, saved, groups, kv.arena.keys, kv.arena.values, position, i)
        if valid is not None:
            commit_tail(kv, index, position, valid)
        state[p] = kv
        return y.view(len(pos), 4, 2048)
    if isinstance(past, DeviceKV):
        previous = past.index_history()
    else:
        previous = None if past is None else past[2:4]
    x = x.reshape(len(pos), 8192)
    compact = length > 8192 and model.w.sparse_kv
    if compact:
        kv = CompactKV.reserve(
            past, position, rows=len(pos), limit=model.limit, graph=model.w.graph
        )
    else:
        kv = DeviceKV.reserve(past, position, rows=len(pos), limit=model.limit)
    if length <= 2048 and (len(pos) == 128 or (len(pos) == 64 and x.device.type == "rpu")):
        # Every complete block is visible. The device supplies the causal
        # triangle and returns only the keys needed by later sparse queries.
        keep = model.limit > 2051
        y, *raw = model.w.graph.causal_block(x, kv.arena.keys, kv.arena.values, position, i, keep)
        index = raw[0] if keep else None
        tail, pool = (
            model.pool_index(index, p + ".indexer.", length, previous) if keep else (None, None)
        )
    else:
        index, saved = model.w.graph.index_rows(x, i)
        if compact or (len(pos) == 128 and position >= 2048):
            tail, pool, _, additive = model.index_mask(
                index, p + ".indexer.", pos, length, previous, additive=not compact, compact=compact
            )
        else:
            if model.limit <= 2051:
                tail = pool = selected = None
                mask = torch.arange(length)[None] <= pos[:, None]
            else:
                tail, pool, selected, mask = model.index_mask(
                    index, p + ".indexer.", pos, length, previous
                )
            additive = additive_mask(pos, length, selected, mask)
        y = model.w.graph.indexed(x, saved, additive, kv.arena.keys, kv.arena.values, position, i)
    kv.tail, kv.pool = tail, pool
    if valid is not None:
        commit_tail(kv, index, position, valid)
    state[p] = kv
    return y.view(len(pos), 4, 2048)
