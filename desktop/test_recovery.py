"""Verify interrupted synthesis and invalidation offline with synthetic test data."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from services import render
from studio_data import tutorial_project

def test_recovery():
    from emotion_arc.performance_plan import build_performance_plan
    from services import engine_story
    project = tutorial_project()
    # Use 24 distinct input strings to test cache recovery independently of any saved production.
    rows = project["story"]["segments"]
    project["story"]["segments"] = [
        dict(row, segment_id=f"s{i+1:04d}", text=f"第{i+1}段。" + row["text"])
        for i, row in enumerate(rows * 4)
    ]
    project["plan"] = build_performance_plan(engine_story(project), project["voices"], contextual=False)
    n = len(project["plan"])
    sample = np.random.default_rng(7).normal(0, 0.03, 24000).astype("float32"), 32000
    with TemporaryDirectory() as root, patch.dict(os.environ, DOUBAO_API_KEY="mock"), patch("dialogue.audition_backends.synthesize") as api:
        def run():
            return render(project, Path(root), -1, lambda *_: None)
        api.side_effect = [sample, TimeoutError()]
        try:
            run()
        except TimeoutError:
            pass
        assert not project["audio"] and len(list(Path(root).glob("cache/*.wav"))) == 1
        api.side_effect = None
        api.return_value = sample
        api.reset_mock()
        assert Path(run()).exists() and api.call_count == n - 1
        api.reset_mock()
        run()
        assert not api.called
        line = next(r for r in project["plan"] if r["speaker"] != "narrator")
        line["speed"] = 1.09 if line["speed"] < 1 else 0.93
        run()
        assert api.call_count == 1
        print("PASS", n, "segments, resume, reuse, one change")

if __name__ == "__main__":
    test_recovery()

