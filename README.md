# 📦 Linear Regression with Stochastic Gradient Descent using **MLX**

A tiny, self‑contained example that shows how to:

* generate synthetic data,
* define a loss function with **MLX**,
* compute gradients automatically,
* run plain stochastic gradient descent (SGD) on the CPU/GPU,
* inspect the final loss and parameter error.

The script is deliberately minimal so it can be copied, experimented with, or used as a template for larger projects that rely on **MLX** (Meta‑Learning eXchange) for high‑performance tensor algebra on Apple 
silicon.

---

## Table of Contents
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running the Example](#running-the-example)
- [What the Code Does](#what-the-code-does)
- [Performance Tips](#performance-tips)
- [License](#license)

---

## Prerequisites

| Component | Minimum Version |
|-----------|-----------------|
| **Python** | 3.9+ (the script was tested with 3.9‑3.12) |
| **MLX**   | `0.29.3` (or newer) |
| **macOS** | 13 (Ventura) or later – required for the `mlx-metal` backend (Apple GPU) |

> **Note:** MLX only runs on macOS because it uses the Metal API for GPU acceleration. The code will still execute on the CPU if a GPU is not available.

---

## Installation

```bash
# 1️⃣ Create (optional) an isolated environment
python3 -m venv venv
source venv/bin/activate   # on Windows use `venv\Scripts\activate`

# 2️⃣ Upgrade pip (highly recommended)
python -m pip install --upgrade pip

# 3️⃣ Install MLX (and the Metal backend)
python -m pip install mlx
```

*If you installed MLX with the `--user` flag, ensure `~/Library/Python/<version>/bin` is on your `$PATH` (see the **Installation Tips** section of the MLX docs).*

---

## Running the Example

```bash
# Save the script as `sgd_regression.py` (or any name you like)
python sgd_regression.py
```

Typical output (values will vary because of randomness):

```
Loss 0.00005, |w-w*| = 0.00364
```

The loss should be close to zero and the Euclidean distance between the learned weights `w` and the true weights `w*` should be tiny, confirming that SGD converged.

---

## What the Code Does (Step‑by‑Step)

```python
import mlx.core as mx
```

1. **Problem dimensions** – 100 features, 1 000 training examples, 10 000 SGD steps.  
2. **Generate a ground‑truth weight vector** `w_star`.  
3. **Create a random design matrix** `X` and noisy labels `y = X @ w_star + ε`.  
4. **Define the MSE loss** (`0.5 * mean(square(...))`).  
5. **Automatically obtain the gradient** via `mx.grad`.  
6. **Initialize parameters** `w` with small random values.  
7. **Iterate**: compute gradient, update `w ← w - lr·grad`, and **force evaluation** with `mx.eval(w)` (necessary for lazy execution).  
8. **Report** the final loss and the Euclidean error `‖w - w_star‖₂`.

All tensor operations are *lazy* by default; `mx.eval` forces actual computation and makes the timing comparable to eager frameworks.

---

## Performance Tips

| Tip | Why it Helps |
|-----|--------------|
| **GPU execution** – set `mx.set_default_device(mx.gpu)` before the loop. | Leverages Apple Silicon GPU via the `mlx-metal` backend. |
| **Mini‑batch SGD** – replace `X @ w` with `X[batch] @ w`. | Reduces per‑iteration work and allows larger data sets. |
| **`mx.jit` (just‑in‑time compilation)** – wrap the loop in `@mx.jit`. | Compiles the whole update step into a single Metal kernel, dramatically speeding up many‑step loops. |
| **Disable printing inside the loop** – I/O is costly. | Keeps the compute bound on the tensor engine. |

You can experiment with those options directly in the script; the core logic remains unchanged.

---

## Contributing

Feel free to fork the repository, open issues, or submit pull requests. Typical contributions include:

* Adding command‑line arguments (`--iters`, `--lr`, etc.).
* Extending to other optimizers (Adam, RMSProp, …).
* Providing a Jupyter notebook with visualisations.
* Benchmarking on different Apple silicon devices.

---

## License

This code is released under the **MIT License** – you’re free to use, modify, and distribute it as you wish. See the `LICENSE` file for the full text.

--- 

**Happy experimenting with MLX!** 🚀
