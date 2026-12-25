"""Train a small MLP on the two moons problem using only tinygrad_lite.

    python examples/train_moons.py
"""

import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tinygrad_lite import MLP, SGD, hinge_loss  # noqa: E402


def make_moons(n=100, noise=0.1, seed=1):
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n):
        t = math.pi * rng.random()
        if i % 2 == 0:
            x1, x2, label = math.cos(t), math.sin(t), -1
        else:
            x1, x2, label = 1 - math.cos(t), 0.5 - math.sin(t), 1
        X.append([x1 + rng.gauss(0, noise), x2 + rng.gauss(0, noise)])
        y.append(label)
    return X, y


def main(epochs=60):
    random.seed(42)
    X, y = make_moons()
    model = MLP(2, [16, 16], 1, activation="relu")
    opt = SGD(model.parameters(), lr=0.1, momentum=0.9)
    print(f"parameters: {len(model.parameters())}")
    for epoch in range(epochs):
        scores = [model(x) for x in X]
        data_loss = hinge_loss(scores, y)
        reg = 1e-4 * sum(p * p for p in model.parameters())
        loss = data_loss + reg
        opt.zero_grad()
        loss.backward()
        opt.lr = 0.1 * (1 - 0.9 * epoch / epochs)
        opt.step()
        acc = sum((s.data > 0) == (t > 0) for s, t in zip(scores, y)) / len(y)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:3d}  loss {loss.data:.4f}  accuracy {acc:.2%}")
    return acc


if __name__ == "__main__":
    main()
