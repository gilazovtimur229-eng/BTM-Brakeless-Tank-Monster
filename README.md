<p align="center">
  <img src="banner.png" alt="BTM: Brakeless Tank Monster" width="100%">
</p>

# BTM: Brakeless Tank Monster

**BTM (Brakeless Tank Monster)** is a high-momentum sign-based neural network optimizer available for both **Python (PyTorch)** and **JavaScript / HTML (TensorFlow.js)**.

## Overview

Standard adaptive optimizers (such as Adam) often slow down on flat plateaus where gradients are small, while pure momentum methods tend to overshoot on sharp turns. Inspired by heavy tank inertia and Google's Lion optimizer, BTM operates in two distinct phases:

1. **Tank Breakthrough Phase (`warmup_steps`):**
   Applies a strong sign-based thrust (`kick = 2.8`) combined with heavy momentum (`mass = 0.94`). By ignoring small gradient magnitudes during the initial steps, BTM moves rapidly across flat regions of the loss landscape.
2. **Turn-Reversal Stabilizer:**
   Tracks whether consecutive steps point in the same direction (`same_dir = cur_sign * prev_sign`):
   - **Consistent direction (`+1`):** Boosts acceleration by `1.35x` to maintain speed on straightaways.
   - **Direction reversal (`-1`):** Reduces the step multiplier to `0.45x` and applies smooth decay after the warmup phase, preventing oscillation and allowing precise convergence.

## Benchmark Results

In coordinate-based image reconstruction benchmarks (SIREN networks with 128–256 hidden units):
- Outpaces both Lion and Adam during the initial warmup phase.
- Reaches **96%–98%+** reconstruction accuracy on complex images, outperforming standard Adam and matching or exceeding tuned Lion.

---

## Usage in Python (PyTorch)

Place `btm.py` in your project directory and import the `BTM` class:

```python
import torch
import torch.nn as nn
from btm import BTM

# 1. Define a neural network
model = nn.Sequential(
    nn.Linear(10, 128),
    nn.SiLU(),
    nn.Linear(128, 1)
)

# 2. Initialize BTM optimizer
optimizer = BTM(
    model.parameters(),
    lr=1e-3,
    mass=0.94,
    kick=2.8,
    warmup_steps=100,
    weight_decay=1e-4
)

loss_fn = nn.MSELoss()

# 3. Training loop
for step in range(500):
    x = torch.randn(32, 10)
    y = torch.randn(32, 1)

    optimizer.zero_grad()
    output = model(x)
    loss = loss_fn(output, y)
    loss.backward()
    optimizer.step()
```

---

## Usage in HTML & JavaScript (TensorFlow.js)

### 1. Browser / HTML Setup

Include TensorFlow.js and `btm.js` in your HTML file:

```html
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>BTM Optimizer Example</title>
  <script src="https://jsdelivr.net"></script>
  <script src="btm.js"></script>
</head>
<body>
  <script>
    // Create trainable variables
    const w = tf.variable(tf.randomNormal());
    const b = tf.variable(tf.zeros());

    // Initialize BTM optimizer
    const optimizer = new BTMOptimizer(tf, {
      lr: 0.01,
      mass: 0.94,
      kick: 2.8,
      warmupSteps: 100
    });

    // Run training steps
    for (let step = 0; step < 300; step++) {
      optimizer.minimize(() => {
        const x = tf.ones();
        const target = tf.zeros();
        const pred = tf.add(tf.matMul(x, w), b);
        return tf.losses.meanSquaredError(target, pred);
      }, false, [w, b]);
    }

    console.log("Training complete.");
  </script>
</body>
</html>
```

### 2. Node.js Setup

```javascript
const tf = require('@tensorflow/tfjs');
const { BTMOptimizer } = require('./btm.js');

const optimizer = new BTMOptimizer(tf, {
  lr: 0.01,
  mass: 0.94,
  kick: 2.8,
  warmupSteps: 100
});
```

---

## Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `lr` | `1e-3` (Python) / `0.01` (JS) | Base learning rate |
| `mass` | `0.94` | Momentum factor (`0.0` to `0.99`) |
| `kick` | `2.8` | Initial sign-thrust multiplier |
| `warmup_steps` (`warmupSteps`) | `100` | Number of steps in the breakthrough phase |
| `weight_decay` (`weightDecay`) | `1e-4` (Python) / `3e-5` (JS) | Decoupled weight decay regularization |

## License

MIT License
