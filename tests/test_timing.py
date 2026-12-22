"""Tests for eval/timing.py and the runtime row of eval/tables.py. Owner: D."""
import csv

import numpy as np

from eval import tables, timing


class Obs:
    T = 10


class Traj:
    obs = Obs()


class Slow:
    def __init__(self):
        self.calls = 0

    def run(self, obs):
        self.calls += 1
        sum(range(2000))


def test_measure_warmup_and_repeats():
    a, b = Slow(), Slow()
    trajs = [Traj() for _ in range(4)]
    t = timing.measure({"a": a, "b": b}, trajs, warmup=2, repeats=3)
    assert set(t) == {"a", "b"} and all(len(v) == 3 for v in t.values())
    assert a.calls == 2 + 3 * 4 and b.calls == 2 + 3 * 4
    assert all(np.all(v > 0) for v in t.values())


def test_learned_without_ckpt_is_skipped():
    built, skipped = timing.build(["kalmannet"], {}, 0, "S0")
    assert not built and "kalmannet" in skipped


def test_write_and_read_runtime(tmp_path):
    times = {"ekf": np.array([100.0, 120.0, 110.0])}
    timing.write_runtime(tmp_path, "S0", 50, 3, times, {"python": "3.12"})
    rows = timing.read_runtime(tmp_path / "runtime.csv")
    assert float(rows["ekf"]["us_per_step_median"]) == 110.0
    assert timing.read_runtime(tmp_path / "missing.csv") == {}
    assert "python: 3.12" in (tmp_path / "runtime_machine.txt").read_text()


def test_table_uses_timing_median():
    summary = {"S0": {"ekf": {"n_traj": "200", "nees_mean": "3.0", "anees_in95": "0.98",
                              "anees_lo": "2.67", "anees_hi": "3.35", "us_per_step_mean": "777"}}}
    runtime = {"ekf": {"scenario": "S0", "n_traj": "50", "repeats": "7", "us_per_step_median": "123.4"}}
    tex = tables.nees_runtime_table(summary, ["ekf"], runtime)
    assert "123" in tex and "777" not in tex and "median over 7 timed passes" in tex
    assert "777" in tables.nees_runtime_table(summary, ["ekf"])
