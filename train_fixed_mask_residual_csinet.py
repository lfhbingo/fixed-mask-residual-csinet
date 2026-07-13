"""Fixed-mask Sparse Residual CsiNet.

Selection: compute mean(|H - mu|, axis=0) per channel across training set,
           pick top K//2 positions per channel -> fixed mask for all samples.
Encoding:  residuals at fixed positions, packed to (2, new_size, new_size).
Architecture: same Conv+2xRefineNet as AE_final.py, no Sigmoid (residuals signed).
Settings:  batch=32, 50 epochs, lr=0.001 -- identical to AE_final.py.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy.io import loadmat
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


RATIO_TO_M = {"1/4": 512, "1/16": 128, "1/32": 64, "1/64": 32}


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_ht(path: Path, n: Optional[int] = None) -> np.ndarray:
    d = loadmat(path)["HT"]
    arr = np.asarray(d[:n] if n else d, dtype=np.float32)
    return arr.reshape(len(arr), 2, 32, 32)


def nmse_db_batch(x: np.ndarray, xh: np.ndarray) -> float:
    values = []
    for i in range(len(x)):
        xi, xhi = x[i].ravel(), xh[i].ravel()
        values.append(10.0 * np.log10(np.sum((xi - xhi) ** 2) / (np.sum(xi ** 2) + 1e-12)))
    return float(np.mean(values))


# ---------------------------------------------------------------------------
# Fixed mask selection (per channel, based on training mean |H - mu|)
# ---------------------------------------------------------------------------

def build_fixed_mask(train: np.ndarray, k_per_ch: int) -> tuple[np.ndarray, np.ndarray]:
    """Select k_per_ch positions per channel with largest mean |H - mu|.

    Returns flat sorted indices (k_per_ch,) for each channel.
    """
    mu0 = train[:, 0, :, :].mean(axis=0)   # (32, 32)
    mu1 = train[:, 1, :, :].mean(axis=0)
    score0 = np.mean(np.abs(train[:, 0, :, :] - mu0[None]), axis=0).ravel()  # (1024,)
    score1 = np.mean(np.abs(train[:, 1, :, :] - mu1[None]), axis=0).ravel()
    idx0 = np.sort(np.argpartition(score0, -k_per_ch)[-k_per_ch:])
    idx1 = np.sort(np.argpartition(score1, -k_per_ch)[-k_per_ch:])
    return idx0.astype(np.int64), idx1.astype(np.int64)


def pack_fixed(data: np.ndarray, idx0: np.ndarray, idx1: np.ndarray,
               mu0: np.ndarray, mu1: np.ndarray, new_size: int) -> np.ndarray:
    """Extract residuals at fixed positions, pad to (N, 2, new_size, new_size)."""
    r0 = data[:, 0, :, :].reshape(len(data), -1)[:, idx0] - mu0.ravel()[idx0]
    r1 = data[:, 1, :, :].reshape(len(data), -1)[:, idx1] - mu1.ravel()[idx1]
    k = len(idx0)
    pad0 = np.pad(r0, ((0, 0), (0, new_size**2 - k)), mode='constant')
    pad1 = np.pad(r1, ((0, 0), (0, new_size**2 - k)), mode='constant')
    return np.stack([pad0, pad1], axis=1).reshape(-1, 2, new_size, new_size).astype(np.float32)


def reconstruct_full(decoded: np.ndarray, mu0: np.ndarray, mu1: np.ndarray,
                     idx0: np.ndarray, idx1: np.ndarray, k: int) -> np.ndarray:
    """Vectorized: background=mu, overwrite fixed positions with mu+decoded residual."""
    n = len(decoded)
    result = np.empty((n, 2, 32, 32), dtype=np.float32)
    result[:, 0] = mu0[None]
    result[:, 1] = mu1[None]
    dec0 = decoded[:, 0].reshape(n, -1)[:, :k]   # (N, k)
    dec1 = decoded[:, 1].reshape(n, -1)[:, :k]
    flat0 = result[:, 0].reshape(n, -1)
    flat1 = result[:, 1].reshape(n, -1)
    flat0[:, idx0] += dec0
    flat1[:, idx1] += dec1
    return result


# ---------------------------------------------------------------------------
# Model (same as AE_final.py: Conv+2xRefineNet, no Sigmoid)
# ---------------------------------------------------------------------------

class RefineBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1), nn.BatchNorm2d(8), nn.LeakyReLU(0.3),
            nn.Conv2d(8, 16, 3, padding=1), nn.BatchNorm2d(16), nn.LeakyReLU(0.3),
            nn.Conv2d(16, 2, 3, padding=1), nn.BatchNorm2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.LeakyReLU(0.3)(x + self.net(x))


class FixedMaskResidualAE(nn.Module):
    def __init__(self, m: int, new_size: int) -> None:
        super().__init__()
        flat = 2 * new_size * new_size
        self.new_size = new_size
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(2, 2, 3, padding=1), nn.BatchNorm2d(2), nn.LeakyReLU(0.3),
        )
        self.compress = nn.Linear(flat, m)
        self.decompress = nn.Linear(m, flat)
        self.refine1 = RefineBlock()
        self.refine2 = RefineBlock()
        self.final_conv = nn.Sequential(
            nn.LeakyReLU(0.3),
            nn.Conv2d(2, 2, 3, padding=1),
            nn.BatchNorm2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder_conv(x).view(x.size(0), -1)
        z = self.compress(z)
        y = self.decompress(z).view(-1, 2, self.new_size, self.new_size)
        y = self.refine1(y)
        y = self.refine2(y)
        return self.final_conv(y)


def flops_for(new_size: int, m: int) -> float:
    hw = new_size * new_size
    f  = 2*2*2*9*hw
    f += 2*(2*hw)*m
    f += 2*m*(2*hw)
    f += 2*(2*9*(2*8 + 8*16 + 16*2)*hw)
    f += 2*2*2*9*hw
    return round(f / 1e6, 3)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@torch.no_grad()
def batch_decode(model: FixedMaskResidualAE, t: torch.Tensor,
                 device: torch.device, bs: int) -> np.ndarray:
    model.eval()
    parts = []
    for i in range(0, len(t), bs):
        parts.append(model(t[i:i+bs].to(device)).cpu().numpy())
    return np.concatenate(parts, axis=0)


def train_one(scenario: str, ratio: str,
              train_data: np.ndarray, val_data: np.ndarray, test_data: np.ndarray,
              args: argparse.Namespace, device: torch.device) -> dict:
    M = RATIO_TO_M[ratio]
    K = M * 4                                     # total selected positions
    k = K // 2                                    # per channel
    new_size = int(np.ceil(np.sqrt(k)))

    mu0 = train_data[:, 0, :, :].mean(axis=0)    # (32,32)
    mu1 = train_data[:, 1, :, :].mean(axis=0)
    idx0, idx1 = build_fixed_mask(train_data, k)

    tr = torch.from_numpy(pack_fixed(train_data, idx0, idx1, mu0, mu1, new_size))
    va = torch.from_numpy(pack_fixed(val_data,   idx0, idx1, mu0, mu1, new_size))
    te = torch.from_numpy(pack_fixed(test_data,  idx0, idx1, mu0, mu1, new_size))

    model = FixedMaskResidualAE(M, new_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(tr, tr), batch_size=args.batch_size,
                        shuffle=True, num_workers=0, pin_memory=device.type == "cuda")

    ckpt_dir = args.output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / f"fmr_{scenario}_{ratio.replace('/','-')}_K{K}_M{M}.pt"

    best_val = float("inf")
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for (x, _) in loader:
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), x)
            loss.backward()
            opt.step()
            total += loss.item()

        dec_va = batch_decode(model, va, device, args.eval_batch_size)
        rec_va = reconstruct_full(dec_va, mu0, mu1, idx0, idx1, k)
        v_nmse = nmse_db_batch(val_data, rec_va)
        if v_nmse < best_val:
            best_val = v_nmse
            torch.save(model.state_dict(), ckpt)
        print(f"{scenario} fmr {ratio} K={K} M={M} new_size={new_size} "
              f"ep={ep:03d} val={v_nmse:.3f}dB", flush=True)

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    dec_te = batch_decode(model, te, device, args.eval_batch_size)
    rec_te = reconstruct_full(dec_te, mu0, mu1, idx0, idx1, k)
    te_nmse = nmse_db_batch(test_data, rec_te)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    f = flops_for(new_size, M)

    return {"scenario": scenario, "ratio": ratio,
            "method": "Fixed-mask Residual CsiNet",
            "k_per_ch": k, "new_size": new_size, "code_dim": M,
            "flops_m": f, "nmse_db": round(te_nmse, 4),
            "params": params, "best_val_nmse": round(best_val, 4),
            "checkpoint": str(ckpt)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--scenario", choices=["indoor", "outdoor", "both"], default="both")
    p.add_argument("--ratios", nargs="+", default=["1/4", "1/16", "1/32", "1/64"])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--train-samples", type=int, default=100000)
    p.add_argument("--val-samples", type=int, default=30000)
    p.add_argument("--test-samples", type=int, default=20000)
    p.add_argument("--output-dir", type=Path, default=Path("fixed_mask_residual"))
    args = p.parse_args()

    torch.manual_seed(11)
    np.random.seed(11)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}", flush=True)

    scenarios = ["indoor", "outdoor"] if args.scenario == "both" else [args.scenario]
    rows = []

    for scenario in scenarios:
        tag = "in" if scenario == "indoor" else "out"
        print(f"\nLoading {scenario}...", flush=True)
        train_d = load_ht(args.root / f"DATA_Htrain{tag}.mat", args.train_samples)
        val_d   = load_ht(args.root / f"DATA_Hval{tag}.mat",   args.val_samples)
        test_d  = load_ht(args.root / f"DATA_Htest{tag}.mat",  args.test_samples)

        for ratio in args.ratios:
            row = train_one(scenario, ratio, train_d, val_d, test_d, args, device)
            rows.append(row)
            out = args.output_dir / "fixed_mask_residual_results.csv"
            with out.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
            print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
