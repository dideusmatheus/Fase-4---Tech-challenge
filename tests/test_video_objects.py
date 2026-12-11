import pytest

from medmonitor.video.objects import Detection, SceneSample, find_absences, summarize_scene


def _sample(t, labels=()):
    return SceneSample(t, tuple(Detection(label, 0.9, (0, 0, 1, 1)) for label in labels))


def test_find_absences_ignores_short_gaps():
    samples = [_sample(0, ["person"]), _sample(1), _sample(2, ["person"])]
    assert find_absences(samples, min_seconds=3) == []


def test_find_absences_reports_long_gap():
    samples = [_sample(0, ["person"])] + [_sample(t) for t in range(1, 6)] + [_sample(6, ["person"])]
    absences = find_absences(samples, min_seconds=3)
    assert len(absences) == 1
    assert (absences[0].start_s, absences[0].end_s) == (1, 6)
    assert absences[0].duration_s == pytest.approx(5)


def test_find_absences_closes_gap_at_the_end():
    samples = [_sample(0, ["person"]), _sample(1), _sample(5)]
    assert find_absences(samples, min_seconds=3)[0].end_s == 5


def test_summarize_scene_counts_people_and_objects():
    samples = [_sample(0, ["person", "chair"]), _sample(1, ["person", "person", "chair", "bed"]), _sample(2)]
    summary = summarize_scene(samples)
    assert summary["amostras_com_pessoa"] == 2
    assert summary["max_pessoas"] == 2
    assert summary["objetos"] == {"chair": 2, "bed": 1}
