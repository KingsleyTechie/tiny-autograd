"""A tiny neural network library on top of the Value engine."""

import random

from .engine import Value


class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []


class Neuron(Module):
    def __init__(self, n_inputs, activation="tanh"):
        scale = (1 / n_inputs) ** 0.5
        self.w = [Value(random.uniform(-scale, scale)) for _ in range(n_inputs)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.activation == "tanh":
            return act.tanh()
        if self.activation == "relu":
            return act.relu()
        if self.activation == "sigmoid":
            return act.sigmoid()
        return act

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    def __init__(self, n_inputs, n_outputs, activation="tanh"):
        self.neurons = [Neuron(n_inputs, activation) for _ in range(n_outputs)]

    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """Multi layer perceptron. The last layer is linear."""

    def __init__(self, n_inputs, hidden, n_outputs=1, activation="tanh"):
        sizes = [n_inputs] + list(hidden) + [n_outputs]
        self.layers = [
            Layer(sizes[i], sizes[i + 1], activation if i < len(sizes) - 2 else "linear")
            for i in range(len(sizes) - 1)
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
            if isinstance(x, Value):
                x = [x]
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


class SGD:
    def __init__(self, params, lr=0.05, momentum=0.0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.velocity = [0.0] * len(self.params)

    def step(self):
        for i, p in enumerate(self.params):
            self.velocity[i] = self.momentum * self.velocity[i] - self.lr * p.grad
            p.data += self.velocity[i]

    def zero_grad(self):
        for p in self.params:
            p.grad = 0.0


def mse_loss(preds, targets):
    return sum((p - t) ** 2 for p, t in zip(preds, targets)) / len(targets)


def hinge_loss(scores, labels):
    """labels must be -1 or +1"""
    return sum((1 + -y * s).relu() for s, y in zip(scores, labels)) / len(labels)
