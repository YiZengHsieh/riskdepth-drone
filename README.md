# RiskDepth

Reference implementation for the manuscript draft:

> **Risk-Selective State Space Scanning With Window Attention for Monocular Depth and Obstacle Avoidance on Consumer Drones**
> IEEE Transactions on Consumer Electronics (draft, 2026-12-13)

Monocular depth and near-field obstacle risk for consumer drones: a collision-risk router conditions a four-direction selective state space scan (near/fast-approaching/thin-structure tokens get short memory and exact window attention; distant smooth regions get long memory), with temporal obstacle-state exchange and inverse-depth / uncertainty / risk heads.

## Status / honesty note

This is a **reference implementation accompanying a manuscript draft**. It
implements the method as described in the paper (router, selective scan,
attention, gate fusion, state exchange, losses) with a random-tensor
forward/backward smoke test (`smoke_test.py`). The experimental numbers in the draft
have **not** been fully validated, and this code does **not** claim to
reproduce the paper's reported results. Train/eval entry points use
synthetic data by default; plug in a real dataset to obtain meaningful
metrics.

## Requirements

- Python 3.10+
- PyTorch 2.0+ (`pip install -r requirements.txt`)

## Quick start

```bash
pip install -r requirements.txt
python smoke_test.py   # CPU forward/backward check, no downloads
python train.py        # synthetic-data training demo
python eval.py         # synthetic-data evaluation demo
```

## Usage

```python
from model import RiskDepth
import torch

model = RiskDepth(dim=64)
rgb = torch.rand(1, 3, 64, 64)
out = model(rgb)                   # inv_depth, uncertainty, risk, s, state
out2 = model(rgb, prev_state=out["state"].detach())  # next frame
```

## Files

- `model.py` — router, selective scan, attention, full network, loss
- `train.py` — training entry point (synthetic data by default)
- `eval.py` — evaluation entry point
- `smoke_test.py` — random-tensor forward/backward check

## License

MIT — see [LICENSE](LICENSE).
