"""The benchmark and the charts load, and the benchmark finds the 2026 file. Nothing is trained here."""
import pandas as pd


def test_benchmark_finds_the_2026_file():
    from src import benchmark, figures  # in here, so that a library that doesn't load fails only this test
    assert len(pd.read_csv(benchmark.DATASET_2026)) == 100_000
