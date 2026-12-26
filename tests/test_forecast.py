import numpy as np
import pytest

from moe_lb.forecast import LastWindow, SinceShift, step_jitter
from moe_lb.synth import synthetic_loads


def loads(**kw):
    # Seeds 0 to 99 are for tests and results; settings were chosen on seeds 11 and 21.
    return synthetic_loads(128, 1, 32, 2048, 8, alpha=0.8, seed=0, **kw)[:, 0]


def next_steps_error(history, forecast):
    """Mean relative error of the forecast for the following 8 steps."""
    errors = []
    for s in range(8, len(history) - 8):
        actual = history[s : s + 8].mean(axis=0)
        predicted = history[s - forecast.span(history[:s]) : s].mean(axis=0)
        errors.append(np.abs(predicted - actual).sum() / actual.sum())
    return np.mean(errors)


@pytest.mark.parametrize(
    "load",
    [{}, {"noise": 0.3}, {"drift_every": 32}, {"drift_every": 32, "noise": 0.3}],
    ids=["steady", "noisy", "drift", "noisy drift"],
)
def test_since_shift_beats_the_fixed_window(load):
    history = loads(**load)
    assert next_steps_error(history, SinceShift()) < 0.95 * next_steps_error(history, LastWindow(8))


def test_span_grows_on_a_steady_load_and_shrinks_after_a_shift():
    history = loads(drift_every=64)
    f = SinceShift()
    assert f.span(history[:64]) == 64
    assert f.span(history[:66]) == 2
    assert 8 <= f.span(history[:80]) <= 16


def test_noise_alone_is_rarely_taken_for_a_shift():
    history = loads(noise=0.5)
    spans = [SinceShift().span(history[:s]) for s in range(64, 128)]
    assert np.median(spans) == 64


def test_jitter_ignores_counting_noise_and_single_shifts():
    assert step_jitter(loads()) < 0.01
    assert step_jitter(loads(drift_every=32)) < 0.01
    assert step_jitter(loads(noise=0.3)) > 0.02


def test_short_histories():
    history = loads()
    for n in (1, 2, 3):
        assert 1 <= SinceShift().span(history[:n]) <= n
        assert LastWindow(8).span(history[:n]) == n
