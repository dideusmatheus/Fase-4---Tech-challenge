from medmonitor.config.settings import VideoConfig


def test_exercises_are_ordered_and_do_not_overlap():
    exercises = VideoConfig().exercises
    for exercise in exercises:
        assert exercise.start_s < exercise.end_s
    for previous, current in zip(exercises, exercises[1:], strict=False):
        assert previous.end_s <= current.start_s


def test_every_exercise_defines_the_expected_angle_range():
    for exercise in VideoConfig().exercises:
        assert exercise.kind in {"dynamic", "static"}
        assert exercise.extension_target_deg is not None
        if exercise.kind == "dynamic":
            assert exercise.flexion_target_deg is not None
            assert exercise.flexion_target_deg < exercise.extension_target_deg
