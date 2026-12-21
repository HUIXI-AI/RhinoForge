"""Internal Qwen4 entry for examples/run.py. Validation is stdlib-only."""

ALIAS = "qwen4-35b-a3b-rtn-g128"
M1_SWITCHES = ("top8_addr", "kv_columns", "kv_read_four", "gdn_resident", "joined_stack",
               "compact_index", "index_prefetch", "parallel_scan", "compare_select", "owner_sum",
               "hc_send", "shared_mlp", "route_network", "direct_v", "serial_ple", "short_full_index",
               "initial_gdn")


def _fields(config, name, required, optional=()):
    table = config.get(name)
    if (not isinstance(table, dict) or not required <= table.keys()
            or table.keys() - required - set(optional)):
        raise ValueError(f"Invalid Qwen4 [{name}] fields, expected {sorted(required | set(optional))}")
    return table


def validate_dedicated(config):
    from examples.common.config import registry_aliases

    if config.keys() - {"qwen4", "input", "run", "cpu", "rpu_execution", "logging"}:
        raise ValueError("Unexpected table for Qwen4 M1")
    profile = _fields(config, "qwen4", {"precision", "max_seq_len"}, {
        "w8_attention_layers", "w8_expert_layers", "full_w8",
    })
    run = _fields(config, "run", {"warmup", "runs", "output_dir", "optimize_m1"}, {
        "profile", "hwperf", "guarded_qsa", "compact_top512", "combined_m1", *M1_SWITCHES,
    })
    if profile["precision"] != "w4a16_rtn_g128" or type(run["optimize_m1"]) is not bool:
        raise ValueError("Qwen4 M1 requires w4a16_rtn_g128 and a boolean optimize_m1")
    for name in ("guarded_qsa", "compact_top512", "combined_m1", *M1_SWITCHES):
        enabled = run.get(name, False)
        if type(enabled) is not bool or (enabled and not run["optimize_m1"]):
            raise ValueError(f"{name} must be a boolean and requires optimize_m1=true when enabled")
    dependencies = {
        "kv_read_four": ("kv_columns",),
        "gdn_resident": ("top8_addr", "kv_columns"),
        "joined_stack": ("gdn_resident",),
        "compact_index": ("gdn_resident",),
        "index_prefetch": ("joined_stack",),
        "owner_sum": ("joined_stack",),
        "hc_send": ("owner_sum",),
        "shared_mlp": ("owner_sum",),
        "route_network": ("owner_sum",),
        "direct_v": ("joined_stack", "kv_read_four"),
        "parallel_scan": ("compact_index",),
        "initial_gdn": ("parallel_scan", "index_prefetch", "direct_v", "compare_select", "hc_send"),
        "short_full_index": ("parallel_scan", "index_prefetch", "direct_v", "compare_select", "hc_send"),
    }
    for name in M1_SWITCHES:
        if run.get(name, False):
            for prerequisite in dependencies.get(name, ("combined_m1",)):
                if not run.get(prerequisite, False):
                    raise ValueError(f"{name} requires {prerequisite}=true")
    layers = profile.get("w8_attention_layers", [])
    if (not isinstance(layers, list) or any(type(i) is not int or i not in range(3, 40, 4) for i in layers)
            or len(set(layers)) != len(layers) or (layers and not run["optimize_m1"])):
        raise ValueError("w8_attention_layers requires distinct full-attention indices and optimize_m1=true")
    execution = config.get("rpu_execution")
    if execution != {"model": {"num_cores": 8}} or type(execution["model"]["num_cores"]) is not int:
        raise ValueError("Qwen4 requires TP8")
    inputs = _fields(config, "input", {"checkpoint", "prompt", "max_new_tokens"}, {
        "expert_cache", "expert_fp8_source", "ple_file", "parallel_ple", "reasoning_effort",
    })
    if inputs.get("reasoning_effort", "off") not in ("off", "low", "high", "xhigh"):
        raise ValueError("Qwen4 reasoning_effort must be off, low, high or xhigh")
    if type(inputs.get("parallel_ple", False)) is not bool:
        raise ValueError("Qwen4 parallel_ple must be a boolean")
    if run.get("serial_ple", False) and "ple_file" not in inputs:
        raise ValueError("serial_ple requires an explicit input.ple_file for verification")
    paths = {"output_dir": run["output_dir"], **inputs}
    for field in ("checkpoint", "prompt", "expert_cache", "expert_fp8_source", "ple_file", "output_dir"):
        if field in paths and (not isinstance(paths[field], str) or not paths[field].strip()):
            raise ValueError(f"Qwen4 {field} must be a nonempty string")
    if run.get("profile") or run.get("hwperf"):
        raise ValueError("Qwen4 M1 does not support tracing in this runner")
    experts, full = profile.get("w8_expert_layers", []), profile.get("full_w8", False)
    if (not isinstance(experts, list) or any(type(i) is not int or not 0 <= i < 40 for i in experts)
            or experts != sorted(set(experts))):
        raise ValueError("w8_expert_layers requires strictly increasing indices 0..39")
    if type(full) is not bool or (full and (layers or experts)):
        raise ValueError("full_w8 must be boolean and cannot be combined with layer overrides")
    if (full or bool(experts)) != ("expert_fp8_source" in inputs):
        raise ValueError("Set input.expert_fp8_source together with w8_expert_layers or full_w8")
    if (full or experts) and not run["optimize_m1"]:
        raise ValueError("w8_expert_layers and full_w8 require optimize_m1=true")
    if run.get("combined_m1", False) and (
        not run.get("compact_top512", False) or run.get("guarded_qsa", False)
        or inputs.get("parallel_ple", False) or full or experts or sorted(layers) != list(range(3, 40, 4))
    ):
        raise ValueError("combined_m1 requires compact_top512, all ten W8 attention layers, "
                         "W4 experts, guarded_qsa=false and parallel_ple=false")
    aliases = registry_aliases()
    if ALIAS not in aliases or (inputs["checkpoint"] in aliases and inputs["checkpoint"] != ALIAS):
        raise ValueError(f"Qwen4 requires {ALIAS} or its local converted checkpoint")
    capacity, count = profile["max_seq_len"], inputs["max_new_tokens"]
    if (type(capacity) is not int or type(count) is not int
            or not 1 <= count < capacity <= 262144):
        raise ValueError("Qwen4 requires 1 <= max_new_tokens < max_seq_len <= 262144")
    if (type(run["warmup"]) is not int or run["warmup"] < 0
            or type(run["runs"]) is not int or run["runs"] < 1
            or any(type(run.get(key, False)) is not bool for key in ("profile", "hwperf"))):
        raise ValueError("Qwen4 needs nonnegative warmup, positive runs and boolean trace flags")


def dispatch_dedicated(config, args, configuration_checked, config_error):
    try:
        validate_dedicated(config)  # Recheck CLI flags applied after binding the TOML.
    except ValueError as exc:
        raise config_error(str(exc)) from exc
    if args.check_config:
        configuration_checked(f"configuration OK: {args.config} (internal Qwen4 M1, syntax and TP8 only)")
        return 0
    from .runner import run_example_config

    return run_example_config(config)
