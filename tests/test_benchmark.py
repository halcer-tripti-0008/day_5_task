"""Task D - the benchmark harness itself is tested (fast, tiny sizes)."""

import json
import math

from ticket_analytics import benchmark


def test_run_benchmark_rows():
    rows = benchmark.run_benchmark(sizes=[10, 200], repeat=2)
    assert [r["n"] for r in rows] == [10, 200]
    for r in rows:
        assert r["results_match"] is True
        assert r["loop_min_s"] > 0 and r["vectorized_min_s"] > 0
        assert r["loop_min_s"] <= r["loop_median_s"]
        assert math.isclose(r["ratio_loop_over_vectorized"], r["loop_min_s"] / r["vectorized_min_s"])


def test_results_match_detects_difference():
    a = {k: 1.0 for k in benchmark.STAT_KEYS}
    assert benchmark.results_match(a, dict(a))
    assert not benchmark.results_match(a, {**a, "mean": 1.1})
    assert not benchmark.results_match({**a, "mean": math.nan}, a)
    assert benchmark.results_match({**a, "mean": math.nan}, {**a, "mean": math.nan})


def test_main_writes_reproducible_report(tmp_path, capsys):
    assert benchmark.main(["--sizes", "50", "--repeat", "2", "--out", str(tmp_path)]) == 0
    md = (tmp_path / "benchmark.md").read_text(encoding="utf-8")
    data = json.loads((tmp_path / "benchmark.json").read_text(encoding="utf-8"))
    assert "| 50 |" in md and "numpy=" in md
    assert data["seed"] == 42 and data["rows"][0]["n"] == 50
    assert "Benchmark" in capsys.readouterr().out
