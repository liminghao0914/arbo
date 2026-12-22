"""The exploration schedule."""

from arbo.schedule import Schedule, ScheduleParams


def test_modes_follow_the_rewards(tmp_path):
    schedule = Schedule(params=ScheduleParams(initial_explore=2, patience=2, explore_rounds=2))
    modes, accepted = [], []
    for reward in (0.5, 0.4, 0.3, 0.2, 0.1, 0.9, 0.1):
        modes.append(schedule.decide().mode)
        accepted.append(schedule.observe(reward=reward, success=True))
    # Two initial explores, exploits until two are rejected in a row, then an explore burst
    # that its first accepted probe ends.
    assert modes == ["explore", "explore", "exploit", "exploit", "explore", "explore", "exploit"]
    assert accepted == [True, False, False, False, False, True, False]
    assert not schedule.observe(reward=1.0, success=False)  # a failed attempt is never accepted

    # A resumed search keeps the schedule it started with.
    schedule.save(tmp_path / "schedule_state.json")
    resumed = Schedule.load(tmp_path / "schedule_state.json", params=ScheduleParams())
    assert resumed.params == schedule.params
    assert resumed.decide() == schedule.decide()
