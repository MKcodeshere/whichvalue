import pytest

from whichvalue.bench.stats import compare


def test_equal_lists():
    result = compare([1, 0, 1, 1], [1, 0, 1, 1])
    assert (result.n, result.ex_a, result.ex_b) == (4, 75, 75)
    assert (result.delta, result.ci_low, result.ci_high) == (0, 0, 0)
    assert (result.wins, result.losses, result.p_value) == (0, 0, 1)


def test_ten_wins_two_losses():
    a = [0] * 10 + [1] * 2 + [1] * 88
    b = [1] * 10 + [0] * 2 + [1] * 88
    result = compare(a, b)
    assert (result.wins, result.losses, result.delta) == (10, 2, 8)
    assert (result.ex_a, result.ex_b) == (90, 98)
    assert result.p_value == pytest.approx(0.0386, abs=5e-5)
    assert result.ci_low == pytest.approx(2, abs=1)
    assert result.ci_high == pytest.approx(15, abs=1)
    assert compare(a, b) == result
    assert compare(a, b, resamples=200, seed=1) != compare(a, b, resamples=200, seed=2)


@pytest.mark.parametrize(("a", "b"), [([], []), ([1], [1, 0])])
def test_bad_lengths(a, b):
    with pytest.raises(ValueError):
        compare(a, b)
