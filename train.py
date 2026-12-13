"""Train RiskDepth.

Default mode trains on synthetic random frames so the pipeline can be checked
end to end without any download. For real training, replace
``synthetic_batch`` with RGB frames and ground-truth inverse depth from your
dataset (e.g. NYU Depth V2, Cityscapes, or drone flight logs), keeping the
same tensor shapes. Motion can come from optical flow magnitude; the coarse
prior can come from a lightweight depth model or the previous frame.
"""
import argparse

import torch

from model import RiskDepth, riskdepth_loss


def synthetic_batch(batch: int, size: int, device):
    rgb = torch.rand(batch, 3, size, size, device=device)
    gt_inv_depth = torch.rand(batch, 1, size, size, device=device) + 0.05
    motion = torch.rand(batch, 1, size, size, device=device)
    return rgb, gt_inv_depth, motion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--size", type=int, default=16, help="frame size (multiple of window=4)")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="riskdepth.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RiskDepth(dim=args.dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    prev_state = None
    for epoch in range(args.epochs):
        model.train()
        rgb, gt_inv_depth, motion = synthetic_batch(args.batch, args.size, device)
        out = model(rgb, motion=motion, prev_state=prev_state)
        loss, parts = riskdepth_loss(out, gt_inv_depth)
        opt.zero_grad()
        loss.backward()
        opt.step()
        prev_state = out["state"].detach()  # temporal state exchange
        print(f"epoch {epoch}: loss={loss.item():.4f} " +
              " ".join(f"{k}={v:.4f}" for k, v in parts.items()))
    torch.save(model.state_dict(), args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
