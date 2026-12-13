"""Evaluate RiskDepth: AbsRel / delta1 on depth, accuracy on the risk map."""
import argparse

import torch

from model import RiskDepth
from train import synthetic_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint from train.py (optional)")
    ap.add_argument("--dim", type=int, default=32)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RiskDepth(dim=args.dim).to(device).eval()
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
    rgb, gt_inv_depth, motion = synthetic_batch(4, 16, device)
    with torch.no_grad():
        out = model(rgb, motion=motion)
    pred_depth = 1.0 / out["inv_depth"]
    gt_depth = 1.0 / gt_inv_depth
    abs_rel = ((pred_depth - gt_depth).abs() / gt_depth).mean().item()
    ratio = torch.maximum(pred_depth / gt_depth, gt_depth / pred_depth)
    delta1 = (ratio < 1.25).float().mean().item()
    gt_risk = (gt_inv_depth > gt_inv_depth.median()).float()
    risk_acc = ((out["risk"] > 0.5).float() == gt_risk).float().mean().item()
    print(f"AbsRel={abs_rel:.4f} delta1={delta1:.4f} risk_acc={risk_acc:.4f} (synthetic batch)")
    print("note: synthetic data only checks the pipeline; it is not a benchmark result.")


if __name__ == "__main__":
    main()
