"""Require identical same-precision tokens, sampled logits and final states."""
import argparse
import json
from pathlib import Path


def compare(current, retained):
    if current["arm"] != "current" or retained["arm"] != "retain":
        raise ValueError("expected current and retain results in that order")
    if current["prompt_sha256"] != retained["prompt_sha256"]:
        raise ValueError("prompt mismatch")
    reference = current["runs"][0]
    checks = ("decode_steps", "output_tokens", "token_sha256", "logit_sha256", "gdn_sha256", "conv_sha256")
    for result in (current, retained):
        for run in result["runs"]:
            if any(run[name] != reference[name] for name in checks):
                raise ValueError(f"full performance request differs for {result['arm']}")
        if any(result["quality"][name] != current["quality"][name] for name in checks):
            raise ValueError(f"sampled validation request differs for {result['arm']}")
    return {
        "same_precision": "bitwise equal",
        "full_output_tokens": reference["output_tokens"],
        "sampled_positions": sorted(map(int, current["quality"]["logit_sha256"])),
        "quality_steps": current["quality"]["decode_steps"],
        "current": current["p50"],
        "retain": retained["p50"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    results = [json.loads((args.directory / f"{arm}.json").read_text()) for arm in ("current", "retain")]
    print(json.dumps(compare(*results), indent=2, allow_nan=False))
