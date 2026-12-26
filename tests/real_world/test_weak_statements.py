"""The exact solver behind the weak-statement benchmark."""
import numpy as np
import pytest

from benchmarks.real_world.weak import lg, parse, sg, solve


def narrow(quantity, value, half=.05):
    kind, A, B = parse(quantity); z = np.log(value) if kind == "OR" else lg(value); f = np.exp if kind == "OR" else sg
    return kind, A, B, float(f(z - half)), float(f(z + half))


def test_parse():
    assert parse("P(a)") == ("P", [("a", 1)], [])
    assert parse("P(a | b, not c)") == ("P", [("a", 1)], [("b", 1), ("c", 0)])
    assert parse("OR(a, b)") == ("OR", [("a", 1)], [("b", 1)])
    with pytest.raises(ValueError):
        parse("E[a] = 3")


def test_two_facts_give_the_exact_answer():
    s = [narrow("P(a)", .2), narrow("P(b)", .4), narrow("OR(a, b)", 6.)]
    p11 = next(x for x in np.linspace(.0801, .1999, 200001) if x * (1 - .2 - .4 + x) / ((.2 - x) * (.4 - x)) >= 6)
    assert solve("a", [("b", 1)], s, width=.2) == pytest.approx(p11 / .4, abs=.004)
    assert solve("a", [("b", 0)], s, width=.2) == pytest.approx((.2 - p11) / .6, abs=.004)


def test_overlapping_facts_are_not_counted_twice():
    s = [narrow("P(t)", .3), narrow("P(a)", .5), narrow("P(b)", .5), narrow("P(t | a)", .45), narrow("P(t | b)", .45)]
    apart = solve("t", [("a", 1), ("b", 1)], s + [narrow("OR(a, b)", 1.)], width=.2)
    same = solve("t", [("a", 1), ("b", 1)], s + [narrow("P(a | b)", .98)], width=.2)
    assert same == pytest.approx(.45, abs=.02) and apart > .55


def test_statements_stack():
    """Independent honest errors: thirty noisy statements beat five."""
    true = {"P(t)": .3, "P(a)": .4, "P(b)": .5, "P(t | a)": .5, "P(t | not a)": 1 / 6}; answer = .5; err = {1: [], 6: []}
    for seed in range(12):
        r = np.random.default_rng(seed)
        for copies in err:
            s = [narrow(q, float(sg(lg(v) + .4 * r.normal())), .66) for q, v in true.items() for _ in range(copies)]
            err[copies].append(abs(lg(solve("t", [("a", 1)], s)) - lg(answer)))
    assert np.mean(err[6]) < .7 * np.mean(err[1])
