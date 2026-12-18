from copy import deepcopy
import unittest

from compare import compare


def arm(name):
    request = {
        "decode_steps": 64,
        "output_tokens": 65,
        "token_sha256": "tokens",
        "logit_sha256": {"0": "first", "64": "last"},
        "gdn_sha256": "gdn",
        "conv_sha256": "conv",
    }
    return dict(arm=name, prompt_sha256="prompt", runs=[deepcopy(request)],
                quality=deepcopy(request), p50={"ttft_ms": 120 if name == "current" else 95})


class CompareTest(unittest.TestCase):
    def test_identical_outputs_allow_timing_differences(self):
        observed = compare(arm("current"), arm("retain"))
        self.assertEqual(observed["full_output_tokens"], 65)
        self.assertEqual(observed["sampled_positions"], [0, 64])

    def test_reject_token_or_state_difference_in_any_run(self):
        for field in ("token_sha256", "gdn_sha256", "conv_sha256"):
            with self.subTest(field=field):
                candidate = arm("retain")
                candidate["runs"].append({**candidate["runs"][0], field: "changed"})
                with self.assertRaisesRegex(ValueError, "full performance request differs"):
                    compare(arm("current"), candidate)

    def test_reject_sampled_logit_difference(self):
        candidate = arm("retain")
        candidate["quality"]["logit_sha256"]["64"] = "changed"
        with self.assertRaisesRegex(ValueError, "sampled validation request differs"):
            compare(arm("current"), candidate)


if __name__ == "__main__":
    unittest.main()
