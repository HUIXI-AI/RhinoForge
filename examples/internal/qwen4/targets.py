"""Internal Qwen4 entry for examples/run.py. Validation is stdlib-only."""

ALIAS = "qwen4-35b-a3b-rtn-g128"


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
    profile = _fields(config, "qwen4", {"precision", "max_seq_len"})
    run = _fields(config, "run", {"warmup", "runs", "output_dir", "optimize_m1"}, {"profile", "hwperf"})
    if profile["precision"] != "w4a16_rtn_g128" or type(run["optimize_m1"]) is not bool:
        raise ValueError("Qwen4 M1 requires w4a16_rtn_g128 and a boolean optimize_m1")
    execution = config.get("rpu_execution")
    if execution != {"model": {"num_cores": 8}} or type(execution["model"]["num_cores"]) is not int:
        raise ValueError("Qwen4 requires TP8")
    inputs = _fields(config, "input", {"checkpoint", "prompt", "max_new_tokens"}, {"expert_cache", "ple_file"})
    paths = {"output_dir": run["output_dir"], **inputs}
    for field in ("checkpoint", "prompt", "expert_cache", "ple_file", "output_dir"):
        if field in paths and (not isinstance(paths[field], str) or not paths[field].strip()):
            raise ValueError(f"Qwen4 {field} must be a nonempty string")
    if run.get("profile") or run.get("hwperf"):
        raise ValueError("Qwen4 M1 does not support tracing in this runner")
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
