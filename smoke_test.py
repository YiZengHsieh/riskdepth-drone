"""CPU forward/backward smoke test with random tensors (no downloads)."""
import torch

from model import RiskDepth, riskdepth_loss


def main():
    torch.manual_seed(0)
    model = RiskDepth(dim=32, num_stages=2)
    rgb = torch.rand(2, 3, 16, 16)
    gt_inv_depth = torch.rand(2, 1, 16, 16) + 0.05
    out = model(rgb, motion=torch.rand(2, 1, 16, 16),
                coarse_inv_depth=torch.rand(2, 1, 16, 16))
    assert out["inv_depth"].shape == (2, 1, 16, 16)
    assert out["uncertainty"].shape == (2, 1, 16, 16)
    assert out["risk"].shape == (2, 1, 16, 16)
    assert out["s"].shape == (2, 16, 16)
    assert out["state"].shape == (2, 32)
    assert (out["inv_depth"] > 0).all() and (out["risk"] >= 0).all() and (out["risk"] <= 1).all()
    # Second frame with temporal state exchange.
    out2 = model(rgb, prev_state=out["state"].detach())
    loss, parts = riskdepth_loss(out2, gt_inv_depth)
    loss.backward()
    print("smoke test passed; loss =", round(loss.item(), 4),
          {k: round(float(v), 4) for k, v in parts.items()})


if __name__ == "__main__":
    main()
