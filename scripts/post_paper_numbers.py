"""
Per-model numbers for the post-paper models (cohort `post-paper` in config/models.yaml), computed with
the camera-ready functions unchanged, so they sit on the same footing as the paper's 12 models.
The camera-ready file (results_v2_metrics/camera_ready_numbers.json) is not touched.

A task a model has no usable results for is recorded as {"missing": "<reason>"}: for example, Opus 5.5's
API refuses every Strategy-Switching item (stop reason "refusal", category reasoning_extraction).

    .venv/bin/python scripts/post_paper_numbers.py [model ...]
"""
import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ / "paper" / "scripts"))
sys.path.insert(0, str(PROJ / "src"))
import camera_ready_numbers as cr  # noqa: E402
import llm  # noqa: E402

OUT = PROJ / "results_v2_metrics" / "post_paper_numbers.json"
PARTS = {
    "wagering": lambda m: cr.pn.wagering(m),
    "deferral": lambda m: {**cr.pn.deferral(m), "clar": cr.clarification(m)},
    "consistency": lambda m: {**cr.pn.consistency(m), "stability": cr.stability(m)},
    "self_review": lambda m: cr.pn.self_review(m),
    "loop": lambda m: cr.loop_row(m),
    "switching": lambda m: {**cr.pn.switching(m), "accepted": cr.switching_accepted(m)},
    "source_monitoring": lambda m: cr.pn.source_monitoring(m),
}


def numbers(m):
    out = {}
    for k, f in PARTS.items():
        try:
            out[k] = f(m)
        except Exception as e:  # no scored results for this task
            out[k] = {"missing": f"{type(e).__name__}: {e}"}
    return out


if __name__ == "__main__":
    models = sys.argv[1:] or [m for m in llm.models(None) if llm.spec(m).get("cohort") == "post-paper"]
    res = {m: numbers(m) for m in models}
    OUT.write_text(json.dumps(res, indent=1, default=float))
    for m, v in res.items():
        print(m, {k: ("missing" if "missing" in x else "ok") for k, x in v.items()})
    print("wrote", OUT)
