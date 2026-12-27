"""Validate the tiny input example without a model, user project or speech service."""

from pathlib import Path
from tempfile import TemporaryDirectory

from emotion_arc.performance_plan import validate_plan
from main import review_batches
from services import engine_story
from studio_data import Library, current_score, imported, read, size, snapshot, tutorial_project, validate


def test_practice_script():
    path = Path(__file__).resolve().parents[1] / "docs/examples/voice_check.json"
    raw = read(path)
    assert set(raw) == {"characters", "segments", "title", "word_count", "story_core"}
    assert not raw["story_core"] and len(raw["segments"]) == 6
    assert all(set(row) == {"speaker", "type", "segment_id", "text"} for row in raw["segments"])
    project = tutorial_project()
    assert raw == project["story"] == imported(path)["story"]
    validate(raw)
    assert size(raw) == raw["word_count"]
    assert not project["arc"] and not project["audio"] and current_score(project) is None
    assert len(project["history"]) == 1 and not project["history"][0]["evaluation"]
    validate_plan(engine_story(project), project["voices"], project["plan"])
    assert len(project["plan"]) == 6 and all(r["emotion"] == "neutral" for r in project["plan"])
    # A repeated first-round review starts a separate trend, even on the same manuscript.
    for k in (1, 1, 2, 3):
        snapshot(project, f"第 {k} 轮", dict(overall_score=3.5 + k / 8))
    assert review_batches(project["history"]) == [0, 1, 2, 2, 2]
    assert current_score(project) == 3.875
    project["requirements"] = "增加测试条件"
    assert current_score(project) is None


def test_library_isolation():
    with TemporaryDirectory() as tmp:
        lib = Library(tmp)
        try:
            lib.demos()
            original = lib.tutorial()
            assert len(lib.items()) == 1 and original == lib.tutorial()
            edit = lib.load(original)
            edit["story"]["segments"][0]["text"] = "此处已修改。"
            lib.store(edit, original)
            other = lib.tutorial()
            assert other != original and lib.load(original) == edit
            lib.archive(other, True)
            another = lib.tutorial()
            assert another not in (other, original)
            assert len(lib.items(True)) == 1 and len(lib.items()) == 2
            lib.demos()
            assert lib.tutorial() == another
        finally:
            lib.db.close()


if __name__ == "__main__":
    test_practice_script()
    test_library_isolation()
    print("PASS: documented input, neutral plan, review batches, edited and archived exercise isolation")
