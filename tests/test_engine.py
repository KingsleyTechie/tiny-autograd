import math
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))

from tinygrad_lite import MLP, SGD, Value, mse_loss, to_dot  # noqa: E402


def numeric_grad(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.mark.parametrize("fn", [
    lambda v: v * v + 3 * v,
    lambda v: (v * 2).tanh(),
    lambda v: v.exp() / (1 + v.exp()),
    lambda v: (v ** 3 - v).relu(),
    lambda v: (v * v + 1).log(),
    lambda v: v.sigmoid() * 4 - 1 / (v * v + 2),
])
def test_gradients_match_finite_differences(fn):
    for x0 in (-1.3, 0.4, 2.1):
        v = Value(x0)
        out = fn(v)
        out.backward()
        expected = numeric_grad(lambda t: fn(Value(t)).data, x0)
        assert math.isclose(v.grad, expected, rel_tol=1e-4, abs_tol=1e-6)


def test_gradient_accumulates_when_value_reused():
    a = Value(3.0)
    b = a + a
    b.backward()
    assert a.grad == 2.0


def test_two_variable_expression():
    a, b = Value(2.0), Value(-3.0)
    c = a * b + b ** 2
    c.backward()
    assert a.grad == -3.0
    assert b.grad == 2.0 + 2 * -3.0


def test_mlp_learns_xor():
    random.seed(0)
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [0, 1, 1, 0]
    model = MLP(2, [8], 1)
    opt = SGD(model.parameters(), lr=0.1, momentum=0.9)
    for _ in range(300):
        loss = mse_loss([model(x) for x in X], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    preds = [round(model(x).data) for x in X]
    assert preds == y


def test_dot_export():
    a = Value(1.0, label="a")
    b = (a * 2).tanh()
    b.backward()
    dot = to_dot(b)
    assert dot.startswith("digraph") and "tanh" in dot


def test_moons_example_reaches_high_accuracy():
    from train_moons import main
    assert main(epochs=40) >= 0.9
