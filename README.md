# tiny-autograd

![tests](https://github.com/KingsleyTechie/tiny-autograd/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)

A tiny automatic differentiation engine and neural network library in pure Python. No NumPy, no PyTorch, about 300 lines in total.

This is the fastest way to truly understand backpropagation. Every deep learning framework does the same thing at a much larger scale.

## Features

* `Value` objects that record every operation and compute gradients with the chain rule
* Supports `+ - * / **`, `exp`, `log`, `tanh`, `relu`, `sigmoid`
* `Neuron`, `Layer` and `MLP` building blocks
* SGD optimiser with momentum
* MSE and hinge losses
* Graphviz export of any computation graph
* Every gradient is tested against finite differences

## Example

```python
from tinygrad_lite import Value

a = Value(2.0)
b = Value(-3.0)
c = a * b + b ** 2
c.backward()

print(a.grad)  # -3.0
print(b.grad)  # -4.0
```

Training a network:

```python
from tinygrad_lite import MLP, SGD, mse_loss

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]

model = MLP(2, [8], 1)
opt = SGD(model.parameters(), lr=0.1, momentum=0.9)

for step in range(300):
    loss = mse_loss([model(x) for x in X], y)
    opt.zero_grad()
    loss.backward()
    opt.step()

print([round(model(x).data) for x in X])  # [0, 1, 1, 0]
```

## Two moons demo

```bash
python examples/train_moons.py
```

A 2 layer ReLU network separates the classic two moons dataset with over 90 percent accuracy.

## Visualise the graph

```python
from tinygrad_lite import Value, to_dot
x = Value(1.5, label="x")
y = (x * x).tanh()
y.backward()
open("graph.dot", "w").write(to_dot(y))
```

Then run `dot -Tpng graph.dot -o graph.png` if you have Graphviz installed.

## How it works

1. Each operation creates a new `Value` and stores a `_backward` function that knows the local derivative.
2. `backward()` sorts the graph topologically.
3. It sets the output gradient to 1 and calls each node's `_backward` in reverse order.
4. Gradients add up (`+=`) so a value used twice receives both contributions.

## Tests

```bash
pip install pytest
pytest -q
```

## License

MIT. Star the repo if it made backprop click for you.
