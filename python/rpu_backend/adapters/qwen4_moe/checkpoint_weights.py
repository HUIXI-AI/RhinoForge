"""Read the converted checkpoint on demand. CPU reference and eager TP8 projections."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

BASE = "model.language_model."
INDEX_SHA = "2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28"


def attention_layers_w8(layers):
    """Freeze zero-based target indices before loading any weight shards."""
    if (not isinstance(layers, (list, tuple))
            or any(type(i) is not int or i not in range(3, 40, 4) for i in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError("w8_attention_layers requires distinct full-attention layers 3, 7, ..., 39")
    return tuple(sorted(layers))


def expert_layers_w8(layers, source):
    """Keep a sorted, unique, immutable set of target layers paired with its source."""
    if (not isinstance(layers, (list, tuple))
            or any(type(i) is not int or not 0 <= i < 40 for i in layers)
            or list(layers) != sorted(set(layers))):
        raise ValueError("w8_expert_layers requires strictly increasing unique target layers 0..39")
    if bool(layers) != (source is not None):
        raise ValueError("W8 expert layers and expert_fp8_source must be supplied together")
    if layers and (not isinstance(source, (str, Path)) or not str(source).strip()):
        raise ValueError("expert_fp8_source must be an FP8 checkpoint directory")
    return tuple(layers)


def graph_counters(graph):
    """Cumulative for this instance. Peak bytes cover native graph scratch, excluding FMB."""
    keys = ("entries", "replays", "recaptures", "segments", "invariant_ok",
            "builds", "evictions", "fast", "native_spm_peak_bytes", "stack_spm_peak_bytes")
    return dict(zip(keys, graph.stats(), strict=True))


def validate(root):
    source = (root / "config.json").read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "3ef2b71b5e12874fd9a992ff462ac49e854b1d44130c73ccffcc3ecffb1925bd"
    ):
        raise ValueError("unexpected converted Qwen4 config")
    config = json.loads(source)
    text = config["text_config"]
    expected = {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "hc_count": 4,
        "hc_lowrank": 256,
        "output_gate_type": "sigmoid",
        "head_dim": 256,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "vocab_size": 248320,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "ple_layer_ids": [2],
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "ngram_size": 3,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "rms_norm_eps": 1e-6,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
    }
    if (
        config.get("architectures") != ["Qwen4MoeForConditionalGeneration"]
        or any(text.get(k) != v for k, v in expected.items())
        or config.get("rtn_metadata", {}).get("source_index_sha256") != INDEX_SHA
        or config["quantization_config"]
        != {
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "desc_act": False,
            "quant_method": "gptq",
            "checkpoint_format": "gptq_v1",
        }
    ):
        raise ValueError("requires the Qwen4-35B-A3B FP8-derived G128 text checkpoint")


def _check_shards(root, filenames):
    """Check tensor boundaries and avoid mixing independently converted expert shards."""
    methods = set()
    for filename in filenames:
        with safe_open(root / filename, framework="pt") as shard:
            if not shard.keys():
                raise ValueError(f"empty Qwen4 shard: {filename}")
            if filename.startswith("experts-"):
                methods.add((shard.metadata() or {}).get("rtn_scale_method", "absmax"))
    if len(methods) != 1 or not methods <= {"absmax", "mse"}:
        raise ValueError("missing, mixed or unknown Qwen4 expert RTN scale methods")
    return methods.pop()


def codes_and_scales(f, name):
    """Expand each little-endian GPTQ word into eight input channels."""
    packed, scale, zeros, index = (f.get_tensor(f"{name}.{field}")
                                   for field in ("qweight", "scales", "qzeros", "g_idx"))
    words, outputs = packed.shape
    channels = 8 * words
    valid_index = torch.arange(channels, dtype=torch.int32) // 128
    if (packed.dtype != torch.int32 or scale.dtype != torch.float16 or scale.shape != (channels // 128, outputs)
            or not torch.equal(index, valid_index) or not torch.all(zeros == 0x77777777)):
        raise ValueError(f"bad GPTQ quartet for {name}")
    bytes_by_output = packed.t().contiguous().view(torch.uint8)
    codes = torch.empty((outputs, channels), dtype=torch.uint8, device=bytes_by_output.device)
    torch.bitwise_and(bytes_by_output, 15, out=codes[:, ::2])
    torch.bitwise_right_shift(bytes_by_output, 4, out=codes[:, 1::2])
    return codes, scale


def pack_signed(codes, scale, group):
    from rpu_backend.quant.grouped_uint4_n32k32 import pack_grouped_uint4_n32k32 as pack_grouped_uint4
    from rpu_backend.quant.grouped_uint4 import pack_grouped_uint4_metadata

    n, k = codes.shape
    # The eager dense W4 ABI takes signed nibbles and G32. Flip both sign
    # bits and duplicate each logical scale. No new rounding of routed weights.
    packed = pack_grouped_uint4(codes[None], partition="col").bitwise_xor_(0x88)
    physical = pack_grouped_uint4_metadata(
        scale.repeat_interleave(group // 32, 0)[None], partition="col"
    )
    payload = packed.view(n, k // 2).to("rpu")
    scales = torch.ops.rpu.w4_pgrp_prepare_metadata(payload, physical.view(32, -1).to("rpu"))
    return payload, scales


def shard_qkv(matrix):
    """Map [L, Q2048|K2048|V4096] to contiguous [8, L, Q256|K256|V512]."""
    slices = matrix.split((2048, 2048, 4096), dim=1)
    return torch.cat([t.reshape(len(t), 8, -1) for t in slices], -1).transpose(0, 1).contiguous()


def pack_gdn(history, carry):
    ranks = 8
    bank = torch.empty((ranks, 4096 + 65536), dtype=torch.float16)
    convolution, pad, matrix = bank.split((3072, 1024, 65536), dim=1)
    convolution.copy_(shard_qkv(history).flatten(1))
    pad.zero_()
    matrix.copy_(carry.reshape(ranks, -1))
    return bank


def unpack_gdn(bank):
    data = bank.cpu().float()
    history, _, carry = data.split((3072, 1024, 65536), dim=1)
    per_token = history.reshape(8, 3, 1024).permute(1, 0, 2)
    q, k, v = (field.reshape(3, -1) for field in per_token.split((256, 256, 512), dim=2))
    return torch.cat((q, k, v), dim=1), carry.contiguous().reshape(32, 128, 128)


def draft_token_ids(path):
    seen = set()
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            for word in line.partition("#")[0].split():
                token = int(word)
                if not 0 <= token < 248320 or token in seen:
                    raise ValueError("invalid Qwen4 draft vocabulary")
                seen.add(token)
    if not 0 < len(seen) <= 7 * 32768:
        raise ValueError("invalid Qwen4 draft vocabulary")
    ids = sorted(seen)
    return torch.tensor(ids + [ids[-1]] * (-len(ids) % 512), dtype=torch.long)


class Weights:
    def __init__(
        self,
        root,
        backend="cpu",
        dense="fp16",
        *,
        grouped=False,
        join_projections=False,
        decode_graph=False,
        expert_cache=None,
        projection_precision="fp16",
        head_precision="fp16",
        hc_spm=False,
        moe_spm=False,
        moe_reduce=False,
        gdn_spm=False,
        block_spm=False,
        rpu_decode=False,
        stack_decode=False,
        stack_prefill=False,
        wide_prefill=False,
        sparse_kv=False,
        device_qsa=False,
        stack_w8=False,
        stack_w4=False,
        w8_attention_layers=(),
        w8_expert_layers=(),
        expert_fp8_source=None,
        packed_stack=False,
        branch_w4=False,
        compact_gates=False,
        fast_stack=False,
        qsa_decode_only=False,
        rpu_selection=False,
        fused_draft=False,
    ):
        self.root = Path(root)
        validate(self.root)
        if backend not in ("cpu", "rpu") or dense not in ("fp16", "w8", "w4"):
            raise ValueError("unsupported execution profile")
        self.device = backend == "rpu"
        self.dense = dense
        self.grouped = self.device and grouped
        if join_projections and (not self.device or dense != "fp16"):
            raise ValueError("joint projections require RPU FP16")
        if decode_graph and not (self.grouped and join_projections):
            raise ValueError("decode graphs require grouped RPU FP16 with joint projections")
        if projection_precision not in ("fp16", "w8", "w4") or head_precision not in (
            "fp16",
            "w8",
            "w4",
        ):
            raise ValueError("invalid Qwen4 projection precision")
        if stack_w4 and stack_w8:
            raise ValueError("choose one decode stack precision")
        self.branch_w4 = branch_w4
        self.compact_gates = compact_gates
        packed_stack = packed_stack or branch_w4 or compact_gates
        if fused_draft and not (packed_stack and rpu_selection and self.grouped and decode_graph):
            raise ValueError("fused draft requires a packed, indexed TP8 stack")
        self.fused_draft = fused_draft
        self.packed_stack = packed_stack
        stack_w8 = stack_w8 or (packed_stack and not stack_w4)
        self.stack_w8 = stack_w8
        self.stack_w4 = stack_w4
        self.w8_attention_layers = attention_layers_w8(w8_attention_layers)
        if self.w8_attention_layers and not (
            stack_w4 and compact_gates and branch_w4 and fast_stack and rpu_selection
            and self.grouped and decode_graph and not fused_draft
            and wide_prefill and sparse_kv and not qsa_decode_only
        ):
            raise ValueError("W8 attention overrides require the optimized W4 greedy stack")
        self.w8_expert_layers = expert_layers_w8(w8_expert_layers, expert_fp8_source)
        self.expert_fp8_source = None
        if self.w8_expert_layers:
            mixed = stack_w4 and branch_w4 and head_precision == "w4"
            full = (stack_w8 and not branch_w4 and head_precision == "w8"
                    and self.w8_expert_layers == tuple(range(40)))
            if not ((mixed or full) and projection_precision == "fp16" and compact_gates
                    and fast_stack and rpu_selection and self.grouped and decode_graph
                    and wide_prefill and sparse_kv and not qsa_decode_only and not fused_draft):
                raise ValueError("W8 experts require a packed greedy target stack")
            from ...quant.qwen4_rtn_int4 import Source

            self.expert_fp8_source = Source(expert_fp8_source)
        self.w8_ready = False
        self.qsa_decode_only = qsa_decode_only
        if wide_prefill and qsa_decode_only:
            raise ValueError("wide prefill requires device attention")
        if sparse_kv and not (wide_prefill and packed_stack and self.grouped and decode_graph):
            raise ValueError("sparse KV requires wide prefill and a packed TP8 stack")
        self.sparse_kv = sparse_kv
        self.wide_prefill = wide_prefill
        stack_prefill = stack_prefill or wide_prefill
        device_qsa = device_qsa or wide_prefill
        self.rpu_selection = rpu_selection
        self.selection_ready = False
        self.device_qsa = device_qsa or qsa_decode_only or rpu_selection
        self.index_ready = False
        self.stack_prefill = stack_prefill
        self.chunk_ready = False
        stack_decode = (
            stack_decode or stack_prefill or self.device_qsa or stack_w8 or stack_w4 or fast_stack
        )
        self.stack_decode = stack_decode
        self.stack_ready = False
        rpu_decode = rpu_decode or stack_decode
        self.rpu_decode = rpu_decode
        block_spm = block_spm or rpu_decode
        moe_reduce = moe_reduce or rpu_decode
        if (gdn_spm or block_spm) and projection_precision != "fp16":
            raise ValueError("device GDN requires FP16 projections")
        hc_spm = hc_spm or block_spm
        gdn_spm = gdn_spm or block_spm
        moe_spm = moe_spm or moe_reduce
        if not decode_graph and (
            projection_precision != "fp16"
            or head_precision != "fp16"
            or hc_spm
            or moe_spm
            or gdn_spm
        ):
            raise ValueError("mixed precision and SPM fusion require TP8 decode graphs")
        self.projection_precision = projection_precision
        self.head_precision = head_precision
        self.hc_spm = hc_spm
        self.moe_spm = moe_spm
        self.moe_reduce = moe_reduce
        self.gdn_spm = gdn_spm
        self.block_spm = block_spm
        self.join_projections = join_projections
        if expert_cache is not None and not self.grouped:
            raise ValueError("TP8 cache requires grouped RPU experts")
        self.expert_paths = {}
        self.graph = None
        self.maps = ExitStack()
        self.files = {}
        self._embedding = None
        self.cache = {}
        self.linear_calls = 0
        raw_index = (self.root / "model.safetensors.index.json").read_bytes()
        if (
            hashlib.sha256(raw_index).hexdigest()
            != "e0f48572caa509ec2b7000d6e5f825de2f616a9a1d5b081c2838ecac502c58e3"
        ):
            raise ValueError("unexpected converted Qwen4 index")
        self.index = json.loads(raw_index)["weight_map"]
        # Check boundaries before transferring the first device tensor.
        self.expert_scale_method = _check_shards(self.root, set(self.index.values()))
        if len(self.w8_expert_layers) == 40:
            self.expert_scale_method = "w8_per_output"
        elif expert_cache is not None:
            from .expert_cache import open_cache

            self.expert_paths = open_cache(self, expert_cache)
        if self.device:
            torch.rpu.set_caching_allocator(True)
            if decode_graph:
                self.graph = torch.classes.rpu.Qwen4Decode(
                    wide_prefill and packed_stack and fast_stack, fused_draft
                )
                if fast_stack:
                    self.graph.set_fast_stack(True)

    def graph_stats(self):
        if self.graph is None:
            return None
        return graph_counters(self.graph)

    def file(self, key):
        path = self.index[key]
        if path not in self.files:
            self.files[path] = self.maps.enter_context(safe_open(self.root / path, framework="pt"))
        return self.files[path]

    def raw(self, key):
        return self.file(key).get_tensor(key)

    def param(self, key):
        if key not in self.cache:
            self.cache[key] = self.raw(key).float()
        return self.cache[key]

    def token_embeddings(self, *, resident=False):
        # Keep the original dtype. The native session and prefill must share
        # one owned table across release_sources(), which drops shard views.
        key = "resident_token_embeddings"
        if key in self.cache:
            return self.cache[key]
        if self._embedding is None:
            self._embedding = self.raw(BASE + "embed_tokens.weight")
        if resident:
            self.cache[key] = self._embedding.clone(memory_format=torch.contiguous_format)
            self._embedding = None
            return self.cache[key]
        return self._embedding

    def embed(self, tokens):
        return self.token_embeddings().index_select(0, tokens).float()

    def prepare(self, w, precision):
        from rpu_backend.runtime.weights import transform_linear_weight

        if precision == "w4":
            from rpu_backend.quant.int4_pgrp_pack import quantize_int4_group_wise

            q, scale, _ = quantize_int4_group_wise(w.float(), 32)
            return pack_signed((q + 8).byte(), scale, 32)
        scale = None
        if precision == "w8":
            w = w.float()
            sc = (w.abs().amax(1) / 127).clamp_min(1e-7).half()
            w = (w / sc[:, None].float()).round_().clamp_(-127, 127).char()
            scale = sc.to("rpu")
        else:
            w = w.half()
        return transform_linear_weight(w.contiguous(), 1, num_cores=8).contiguous().to("rpu"), scale

    def run(self, x, prepared):
        w, scale = prepared
        shape = x.shape[:-1]
        compact = (
            x.ndim == 2
            and len(x) in (2, 4)
            and x.size(1) == 2048
            and self.packed_stack
            and w.size(0) <= 16384
            and w.size(0) % 128 == 0
        )
        if self.graph is not None and x.ndim == 2 and (len(x) == 1 or compact):
            self.linear_calls += 1
            if scale is not None:
                return self.graph.quantized(x, [w], [scale])
            return self.graph.linear(x, [w])
        x = x.reshape(-1, x.size(-1)).half().contiguous().to("rpu")
        self.linear_calls += 1
        if self.graph is not None and scale is not None:
            out = torch.ops.rpu.linear_with_accumulation(x, w, None, 1, 8, True, scale)
        elif w.dtype == torch.uint8:
            out = torch.ops.rpu.linear_w4a16(x, w, scale, None)
        elif w.dtype == torch.int8:
            out = torch.ops.rpu.linear_w8a16(x, w, scale, None)
        else:
            out = torch.ops.rpu.linear_with_accumulation(x, w, None, 1, 8, True)
        if self.rpu_decode:
            return torch.ops.rpu.qwen4_prefill_read(out).view(*shape, -1)
        return out.cpu().float().view(*shape, -1)

    def precision_for(self, name):
        # Column-parallel TP8. Compact PLE uses its own W8 policy,
        # independent of attention projections and the output head.
        if self.graph is not None:
            if self.compact_gates and name in (
                BASE + "layers.1.ple.key_proj",
                BASE + "layers.1.ple.value_proj",
            ):
                return "w8"
            if name == "lm_head":
                return self.head_precision
            group, _, role = name.rpartition(".")
            if (
                group.endswith(".linear_attn") and role in ("in_proj_qkv", "in_proj_z", "out_proj")
            ) or (
                group.endswith(".self_attn") and role in ("q_proj", "k_proj", "v_proj", "o_proj")
            ):
                return self.projection_precision
        return self.dense

    def dense_parts(self, name):
        if name not in self.cache:
            # Bound temporary FP32 conversions even for the 248320-row head.
            w = self.raw(name + ".weight")
            precision = self.precision_for(name)
            tile = (
                32768
                if name == "lm_head"
                and self.graph is not None
                and self.packed_stack
                and precision == "w4"
                else 16384
            )
            self.cache[name] = [self.prepare(part, precision) for part in w.split(tile)]
        return self.cache[name]

    def install_draft_vocab(self, path):
        """Prepare a separate static W4 head for proposals. Targets keep every row."""
        if (
            not self.fused_draft
            or self.head_precision != "w4"
            or self.graph is None
            or "draft_vocab" in self.cache
        ):
            raise ValueError("draft vocabulary requires a fresh packed W4 MTP owner")
        ids = draft_token_ids(path)
        head = self.raw("lm_head.weight")
        params, scales = [], []
        for chunk in ids.split(32768):
            packed, scale = self.prepare(head.index_select(0, chunk), "w4")
            params.append(packed)
            scales.append(scale)
        self.cache["draft_vocab"] = ids, params, scales

    def choose_draft(self, x):
        mapping, packed, metadata = self.cache["draft_vocab"]
        self.linear_calls += len(packed)
        local = self.graph.choose_draft(x, packed, metadata)
        return mapping.index_select(0, local)

    def gate_matrix(self, *names):
        # Retain the original weights for multi-row prefill. Decode consumes
        # K-major FP32 tiles, including the two adjacent decay/beta branches.
        key = ("gate_matrix", names)
        if key not in self.cache:
            rows = [self.param(name + ".weight") for name in names]
            w = rows[0] if len(rows) == 1 else torch.cat(rows)
            self.cache[key] = w.t().contiguous()
        return self.cache[key]

    def hc_weights(self, p, final):
        key = ("decode_hc", p, final)
        if key not in self.cache:
            norm = 1 + self.param(p + ".hc_norm.weight").view(4, 2048)
            down = self.dense_parts(p + ".input_mix_weight_down")[0][0]
            up = self.dense_parts(p + ".input_mix_weight_up")[0][0]
            inject = None if final else self.gate_matrix(p + ".block_inject_weight")
            self.cache[key] = (norm, down, up, inject)
        return self.cache[key]

    def decode_hc(self, x, p, final):
        self.linear_calls += 2
        fn = self.graph.hc_spm if self.hc_spm else self.graph.hc
        outputs = fn(x, *self.hc_weights(p, final))
        return outputs[0] if final else (outputs[0], outputs[1])

    def linear(self, x, name):
        key = name + ".weight"
        if not self.device or name.endswith(
            (
                ".gate",
                "shared_expert_gate",
                "block_inject_weight",
                "in_proj_a",
                "in_proj_b",
            )
        ):
            return F.linear(x, self.param(key))
        parts = self.dense_parts(name)
        if (
            self.graph is not None
            and name == "lm_head"
            and (len(x) == 1 or (len(x) in (2, 4) and self.packed_stack))
        ):
            self.linear_calls += len(parts)
            if parts[0][1] is not None:
                return self.graph.quantized(x, [w for w, _ in parts], [s for _, s in parts])
            return self.graph.linear(x, [pair[0] for pair in parts])
        parts = [self.run(x, pair) for pair in parts]
        return torch.cat(parts, -1) if len(parts) > 1 else parts[0]

    def projections(self, x, *names):
        """Share a single upload and TP8 launch across projections of the same input."""
        if not self.join_projections:
            return tuple(self.linear(x, name) for name in names)
        packed, widths = self.joint_parts(x, names)
        return self.run(x, packed).split(widths, dim=-1)

    def joint_parts(self, x, names):
        if names not in self.cache:
            tensors = [self.raw(name + ".weight") for name in names]
            widths = tuple(w.size(0) for w in tensors)
            if any(w.ndim != 2 or w.size(1) != x.size(-1) for w in tensors):
                raise ValueError("incompatible Qwen4 projection inputs")
            if sum(widths) > 16384 or any(n % 512 for n in widths):
                raise ValueError("unsupported joint TP8 width")
            precision = self.precision_for(names[0])
            if any(self.precision_for(key) != precision for key in names):
                raise ValueError("cannot join projections with different precisions")
            self.cache[names] = (self.prepare(torch.cat(tensors), precision), widths)
        return self.cache[names]

    def gdn_aux(self, p):
        aux = torch.zeros(8, 384, dtype=torch.float16)
        aux[:, :4] = self.param(p + ".A_log").view(8, 4)
        aux[:, 128:132] = self.param(p + ".dt_bias").view(8, 4)
        aux[:, 256:] = self.param(p + ".norm.weight")
        conv = self.param(p + ".conv1d.weight")[:, 0, :].T
        return shard_qkv(conv).half().to("rpu"), aux.to("rpu")

    def attention_aux(self, p, tables):
        norms = torch.cat([self.param(p + f".{name}_norm.weight") for name in "qk"])
        return (1 + norms).half().to("rpu"), *tables

    def mixer_weights(self, p):
        key = ("mixer_spm", p)
        if key not in self.cache:
            if p.endswith(".self_attn"):
                names = tuple(p + f".{b}_proj" for b in "qkv")
                proj, _ = self.joint_parts(torch.empty(0, 2048), names)
                self.cache[key] = [proj[0]]
            else:
                names = (p + ".in_proj_qkv", p + ".in_proj_z")
                proj, _ = self.joint_parts(torch.empty(0, 2048), names)
                # Four heads per TP shard. Keep A and B at independent aligned offsets.
                ab = torch.zeros(8, 128, 2048, dtype=torch.float16)
                ab[:, :4] = self.param(p + ".in_proj_a.weight").view(8, 4, 2048)
                ab[:, 64:68] = self.param(p + ".in_proj_b.weight").view(8, 4, 2048)
                self.cache[key] = [
                    proj[0],
                    self.prepare(ab.flatten(0, 1), "fp16")[0],
                    *self.gdn_aux(p),
                    self.dense_parts(p + ".out_proj")[0][0],
                ]
        return self.cache[key]

    def attention_weights(self, p, tables):
        key = ("attention_spm", p)
        if key not in self.cache:
            self.cache[key] = [
                self.mixer_weights(p)[0],
                self.dense_parts(p + ".o_proj")[0][0],
                *self.attention_aux(p, tables),
            ]
        return self.cache[key]

    def dense_attention(self, x, p, hc_name, arena, position, tables):
        self.linear_calls += 4
        return self.graph.attention_spm(
            x,
            self.attention_weights(p, tables),
            list(self.hc_weights(hc_name, False)),
            arena.keys,
            arena.values,
            position,
        )

    def decode_mixer(self, x, p, past=None, hc_name=None, *, index=False):
        full = p.endswith(".self_attn")
        if not full and isinstance(past, tuple):
            past = pack_gdn(*past).to("rpu")
        if (full and past is not None) or (not full and past is None):
            raise ValueError("invalid Qwen4 mixer state")
        hc = list(self.hc_weights(hc_name, False)) if hc_name else []
        self.linear_calls += (1 if full else 3) + (2 if hc else 0)
        weights = self.mixer_weights(p)
        if index:
            weights = [*weights, self.dense_parts(p + ".indexer.index_qk_proj")[0][0]]
            self.linear_calls += 1
        return self.graph.mixer_spm(x, weights, past, hc)

    def decode_gdn(self, x, p, history, carry):
        key = ("step_gdn", p)
        if key not in self.cache:
            names = (p + ".in_proj_qkv", p + ".in_proj_z")
            inputs, _ = self.joint_parts(x, names)
            output = self.dense_parts(p + ".out_proj")[0]
            params = (
                self.param(p + ".conv1d.weight")[:, 0, :].T.contiguous(),
                self.gate_matrix(p + ".in_proj_a", p + ".in_proj_b"),
                -self.param(p + ".A_log").exp(),
                self.param(p + ".dt_bias"),
                self.param(p + ".norm.weight"),
            )
            self.cache[key] = inputs, output, params
        inputs, output, params = self.cache[key]
        v, hist, state = torch.ops.rpu.qwen4_gdn_step_cpu(
            x, self.run(x, inputs), history, carry, *params
        )
        return self.run(v, output), (hist, state)

    def decode_moe(self, x, p):
        if self.w8_expert_layers:
            raise ValueError("W8 experts require the installed target stack")
        key = ("step_moe_tiled" if self.rpu_decode else "step_moe", p)
        if key not in self.cache:
            shared = p + ".shared_expert."
            gu, _ = self.joint_parts(x, (shared + "gate_proj", shared + "up_proj"))
            self.cache[key] = (
                self.param(p + ".gate.weight").view(4, 64, 2048).transpose(1, 2).contiguous()
                if self.rpu_decode
                else self.gate_matrix(p + ".gate"),
                list(self.cache[p + ".experts"]),
                gu[0],
                self.dense_parts(shared + "down_proj")[0][0],
                self.param(p + ".shared_expert_gate.weight"),
            )
        self.linear_calls += 4
        if self.moe_reduce:
            return self.graph.moe_reduce(x, *self.cache[key])
        fn = self.graph.moe_spm if self.moe_spm else self.graph.moe
        return fn(x, *self.cache[key])

    def expert(self, x, name):
        if self.w8_expert_layers:
            raise ValueError("W8 experts require the installed target stack")
        if self.device and name in self.cache:
            gu, down = self.cache[name]
        else:
            f = self.file(name + ".gate_proj.qweight")
            mats = [codes_and_scales(f, name + "." + p + "_proj") for p in ("gate", "up", "down")]
            if not self.device:

                def apply(y, pair):
                    codes, sc = pair
                    n, k = codes.shape
                    w = (codes.float().view(n, -1, 128) - 8) * sc.T[:, :, None]
                    return F.linear(y, w.view(n, k))

                return apply(F.silu(apply(x, mats[0])) * apply(x, mats[1]), mats[2])
            gu = pack_signed(
                torch.cat((mats[0][0], mats[1][0])),
                torch.cat((mats[0][1], mats[1][1]), 1),
                128,
            )
            down = pack_signed(*mats[2], 128)
            self.cache[name] = gu, down
        gate, up = self.run(x, gu).chunk(2, -1)
        return self.run(F.silu(gate) * up, down)

    def release_sources(self):
        self._embedding = None
        self.files.clear()
        self.maps.close()

    def close(self):
        self.graph = None
        self.cache.clear()
        self.release_sources()
