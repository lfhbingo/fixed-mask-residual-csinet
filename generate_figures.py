"""Generate all three paper figures for NAECON 2026 submission.

Fig 1: System block diagram (UE -> Encoder -> Feedback -> BS Decoder)
Fig 2: Importance score map + selected position masks (indoor)
Fig 3: NMSE vs FLOPs comparison plots (indoor + outdoor)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.io import loadmat
from pathlib import Path

OUT = Path("D:/codex/NAECON2026/2026_NAECON_CSI_2_Page/figures")
OUT.mkdir(exist_ok=True)
DATA = Path("D:/codex/DATASET/COST2100")

# ─────────────────────────────────────────────────────────────────────
# FIGURE 1 – System block diagram
# ─────────────────────────────────────────────────────────────────────

def make_fig1():
    """Full two-column system diagram in style of VTC2024 reference paper.

    Layout mirrors reference Fig.1: left-to-right flow, CSI grid icons,
    colored layer nodes inside Encoder/Decoder, RefineNet teal boxes,
    offline/shared elements in a lower row, legend at bottom.
    """
    W, H = 7.16, 2.80   # IEEE two-column text width (inches)
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    np.random.seed(42)

    # ── Color palette (matches reference paper conventions) ──
    C_CONV  = "#1565C0"   # Conv 3×3 + BN  node
    C_FC    = "#B71C1C"   # Dense / Linear  node
    C_RELU  = "#1976D2"   # LeakyReLU arrow
    C_REF   = "#00838F"   # RefineNet block (teal)
    C_MASK  = "#6A1B9A"   # shared offline (purple)
    C_SCORE = "#E65100"   # importance scoring (orange)
    C_EXT   = "#2E7D32"   # extract / unpack (green)
    C_FED   = "#B71C1C"   # feedback channel (dark red)

    # ── Layout constants ──
    DIVX   = 3.58   # UE | BS vertical divider x
    MY     = 1.70   # main row center y
    SY     = 0.62   # shared-param row center y
    BH     = 0.40   # main block height
    SH     = 0.27   # shared-param block height

    # Block x-centers and widths
    EXT_CX  = 1.38;  EXT_W  = 0.84
    ENC_CX  = 2.55;  ENC_W  = 0.98
    DEC_CX  = 4.50;  DEC_W  = 1.16
    UNP_CX  = 5.78;  UNP_W  = 0.72
    MRG_R   = 0.135; MRG_X  = 6.50
    OCSI_X  = 6.91   # output CSI icon center x

    # Bottom row
    SCR_CX  = 0.60;  SCR_W  = 0.72
    MSK_CX  = 1.60;  MSK_W  = 0.84   # slightly right of EXT so arrow leans cleanly
    MU_CX   = UNP_CX; MU_W  = UNP_W

    # ── Helpers ──
    def rbox(cx, cy, w, h, fc, ec, lw=0.9, r=0.04):
        ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
            boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, zorder=3))

    def t(x, y, s, fs=6.5, ha="center", va="center", **kw):
        ax.text(x, y, s, fontsize=fs, ha=ha, va=va, zorder=6, **kw)

    def arr(x0, y0, x1, y1, col="#333", lw=1.05, ms=7, sa=1, sb=1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=lw,
                           mutation_scale=ms, shrinkA=sa, shrinkB=sb), zorder=4)

    def node(cx, cy, fc, label="", r=0.080):
        """Colored circle for a single network layer."""
        ax.add_patch(plt.Circle((cx, cy), r, fc=fc, ec="white", lw=0.5, zorder=5))
        if label:
            t(cx, cy, label, fs=4.8, color="white", fontweight="bold")

    def narr(x0, y, x1, col=C_RELU, lw=1.15):
        """Short horizontal arrow between layer nodes."""
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=lw,
                           mutation_scale=7, shrinkA=0, shrinkB=0), zorder=5)

    def refnet_box(cx, cy, label):
        ax.add_patch(FancyBboxPatch((cx - 0.115, cy - 0.103), 0.23, 0.206,
            boxstyle="round,pad=0.018", fc=C_REF, ec="#004D40", lw=0.85, zorder=4))
        t(cx, cy, label, fs=5.0, color="white", fontweight="bold")

    def csi_icon(cx, cy, s=0.36, seed=1):
        """4×4 CSI matrix grid icon — angular-delay energy in left columns."""
        n = 4; cs = s / n
        rng = np.random.RandomState(seed)
        for row in range(n):
            for col in range(n):
                v = min(1.0, max(0.05, rng.exponential(0.38 / (col * 0.9 + 0.45))))
                color = plt.cm.Blues(0.12 + 0.72 * min(v, 1.0))
                ax.add_patch(FancyBboxPatch(
                    (cx - s/2 + col*cs + 0.004, cy - s/2 + row*cs + 0.004),
                    cs - 0.008, cs - 0.008,
                    boxstyle="square,pad=0", fc=color, ec="none", lw=0, zorder=3))
        ax.add_patch(plt.Rectangle((cx - s/2, cy - s/2), s, s,
            fc="none", ec="#336699", lw=0.9, zorder=4))

    # ── UE / BS header + divider ──
    ax.plot([DIVX, DIVX], [0.24, H - 0.10],
            color="#999", lw=0.85, ls="--", zorder=1)
    t(DIVX * 0.5, H - 0.12, "User Equipment (UE)",
      fs=7.5, fontweight="bold", color="#1a3a5c")
    t(DIVX + (W - DIVX) * 0.5, H - 0.12, "Base Station (BS)",
      fs=7.5, fontweight="bold", color="#5c1a1a")

    # ═══════════════════════════════════════
    # INPUT CSI ICON
    # ═══════════════════════════════════════
    CSI_X = 0.26
    csi_icon(CSI_X, MY, s=0.36, seed=3)
    t(CSI_X, MY - 0.27, r"CSI $\mathbf{H}$", fs=6.0)

    # ═══════════════════════════════════════
    # EXTRACT & PACK  (main row)
    # ═══════════════════════════════════════
    rbox(EXT_CX, MY, EXT_W, BH, fc="#E8F5E9", ec=C_EXT, lw=1.05)
    t(EXT_CX, MY + 0.07, "Extract & Pack", fs=6.5, fontweight="bold")
    t(EXT_CX, MY - 0.08, r"$\mathbf{R}[\Omega]$", fs=6.2, color="#444")

    # CSI → Extract
    arr(CSI_X + 0.19, MY, EXT_CX - EXT_W/2, MY)

    # ═══════════════════════════════════════
    # ENCODER  (main row)
    # ═══════════════════════════════════════
    rbox(ENC_CX, MY, ENC_W, BH, fc="#E3F2FD", ec="#0D47A1", lw=1.05)
    t(ENC_CX, MY + BH/2 - 0.09, "Encoder", fs=6.5, fontweight="bold", color="#0D47A1")

    # Layer nodes: Conv → (LeakyReLU) → FC  (centered in box)
    NL = ENC_CX - 0.22;  NR = ENC_CX + 0.20;  NY = MY - 0.02
    node(NL, NY, C_CONV, "C")
    narr(NL + 0.09, NY, NR - 0.09)
    node(NR, NY, C_FC,   "F")
    # Sub-label BELOW the box (outside, no overlap)
    t(ENC_CX, MY - BH/2 - 0.065, "Conv 3×3 + FC", fs=5.4, color="#555")

    # Extract → Encoder
    arr(EXT_CX + EXT_W/2, MY, ENC_CX - ENC_W/2, MY)

    # ═══════════════════════════════════════
    # FEEDBACK ARROW  (Encoder → BS)
    # ═══════════════════════════════════════
    FED_MID_X = (ENC_CX + ENC_W/2 + DIVX + 0.22) / 2
    t(FED_MID_X, MY + 0.23, r"$M{\times}1$ Codeword",
      fs=6.2, color=C_FED, fontweight="bold")
    t(FED_MID_X, MY + 0.09, "Feedback", fs=5.5, color=C_FED, style="italic")
    arr(ENC_CX + ENC_W/2, MY, DIVX + 0.22, MY, col=C_FED, lw=1.6, ms=10, sa=0, sb=0)

    # ═══════════════════════════════════════
    # DECODER  (BS main row)
    # ═══════════════════════════════════════
    rbox(DEC_CX, MY, DEC_W, BH, fc="#E3F2FD", ec="#0D47A1", lw=1.05)
    t(DEC_CX, MY + BH/2 - 0.09, "Decoder", fs=6.5, fontweight="bold", color="#0D47A1")

    # Layer nodes: FC → RefineNet1 → RefineNet2  (centered in box)
    DF_X  = DEC_CX - 0.42
    DR1_X = DEC_CX - 0.06
    DR2_X = DEC_CX + 0.30
    DNY   = MY - 0.02
    node(DF_X, DNY, C_FC, "F")
    narr(DF_X + 0.09, DNY, DR1_X - 0.12)
    refnet_box(DR1_X, DNY, "Ref\n1")
    narr(DR1_X + 0.12, DNY, DR2_X - 0.12)
    refnet_box(DR2_X, DNY, "Ref\n2")
    # Sub-label BELOW the box (outside, no overlap)
    t(DEC_CX, MY - BH/2 - 0.065, "FC + 2×RefineNet", fs=5.4, color="#555")

    # received codeword → Decoder
    arr(DIVX + 0.22, MY, DEC_CX - DEC_W/2, MY, col="#333", sa=0, sb=0)

    # ═══════════════════════════════════════
    # UNPACK  (BS main row)
    # ═══════════════════════════════════════
    rbox(UNP_CX, MY, UNP_W, BH, fc="#E8F5E9", ec=C_EXT, lw=1.05)
    t(UNP_CX, MY + 0.07, "Unpack", fs=6.5, fontweight="bold")
    t(UNP_CX, MY - 0.08, r"$\hat{\mathbf{R}}[\Omega]$", fs=6.2, color="#444")

    # Decoder → Unpack
    arr(DEC_CX + DEC_W/2, MY, UNP_CX - UNP_W/2, MY)

    # ═══════════════════════════════════════
    # MERGE  ⊕
    # ═══════════════════════════════════════
    ax.add_patch(plt.Circle((MRG_X, MY), MRG_R,
        fc="#FFFDE7", ec="#E65100", lw=1.25, zorder=3))
    t(MRG_X, MY, r"$\oplus$", fs=10, color="#E65100", fontweight="bold")

    # Unpack → Merge
    arr(UNP_CX + UNP_W/2, MY, MRG_X - MRG_R, MY)

    # ═══════════════════════════════════════
    # OUTPUT CSI ICON
    # ═══════════════════════════════════════
    csi_icon(OCSI_X, MY, s=0.36, seed=8)
    t(OCSI_X, MY - 0.27, r"Recon. $\hat{\mathbf{H}}$", fs=6.0)

    # Merge → output CSI
    arr(MRG_X + MRG_R, MY, OCSI_X - 0.19, MY)

    # ═══════════════════════════════════════
    # BOTTOM ROW — offline / shared elements
    # ═══════════════════════════════════════

    # Importance Scoring  [UE, offline]
    rbox(SCR_CX, SY, SCR_W, SH, fc="#FFF8E1", ec=C_SCORE, lw=0.9)
    t(SCR_CX, SY + 0.045, "Importance", fs=6.2, fontweight="bold")
    t(SCR_CX, SY - 0.045, "Scoring", fs=5.8, color="#555")
    t(SCR_CX, SY + SH/2 + 0.065, "(offline)", fs=5.2, color="#a07800", style="italic")

    # CSI → Importance Scoring (diagonal down)
    arr(CSI_X + 0.10, MY - 0.19, SCR_CX + SCR_W/2 - 0.05, SY + SH/2,
        col=C_SCORE, lw=0.85, ms=6, sa=0, sb=0)

    # Fixed Mask Ω  [shared between UE and BS]
    rbox(MSK_CX, SY, MSK_W, SH, fc="#EDE7F6", ec=C_MASK, lw=1.0)
    t(MSK_CX, SY + 0.045, r"Fixed Mask $\Omega$", fs=6.2, fontweight="bold")
    t(MSK_CX, SY - 0.045, "(shared offline)", fs=5.5, color="#666")

    # Scoring → Fixed Mask (right arrow, bottom row)
    arr(SCR_CX + SCR_W/2, SY, MSK_CX - MSK_W/2, SY, col=C_MASK, lw=0.9, ms=7)

    # Fixed Mask → Extract & Pack (upward arrow)
    arr(MSK_CX, SY + SH/2, EXT_CX, MY - BH/2, col=C_MASK, lw=0.9, ms=6, sa=0, sb=0)

    # Baseline μ  [shared at BS]
    rbox(MU_CX, SY, MU_W, SH, fc="#EDE7F6", ec=C_MASK, lw=1.0)
    t(MU_CX, SY + 0.045, r"Baseline $\boldsymbol{\mu}$", fs=6.2, fontweight="bold")
    t(MU_CX, SY - 0.045, "(shared offline)", fs=5.5, color="#666")

    # Baseline μ → Merge ⊕ (diagonal up)
    arr(MU_CX, SY + SH/2, MRG_X, MY - MRG_R, col=C_MASK, lw=0.9, ms=6, sa=0, sb=0)

    # ═══════════════════════════════════════
    # LEGEND  (bottom strip)
    # ═══════════════════════════════════════
    LY = 0.15
    LX = 0.22

    # Conv node sample
    ax.add_patch(plt.Circle((LX, LY), 0.065, fc=C_CONV, ec="white", lw=0.4, zorder=6))
    t(LX, LY, "C", fs=4.5, color="white", fontweight="bold")
    t(LX + 0.115, LY, "Conv 3×3 + BN", fs=5.4, ha="left", va="center")

    # FC node sample
    ax.add_patch(plt.Circle((LX + 1.52, LY), 0.065, fc=C_FC, ec="white", lw=0.4, zorder=6))
    t(LX + 1.52, LY, "F", fs=4.5, color="white", fontweight="bold")
    t(LX + 1.635, LY, "Dense; Linear", fs=5.4, ha="left", va="center")

    # LeakyReLU arrow sample
    ax.annotate("", xy=(LX + 3.07, LY), xytext=(LX + 2.80, LY),
        arrowprops=dict(arrowstyle="-|>", color=C_RELU, lw=1.2, mutation_scale=7), zorder=6)
    t(LX + 3.18, LY, r"LeakyReLU $\alpha$=0.3", fs=5.4, ha="left", va="center")

    # RefineNet block sample
    ax.add_patch(FancyBboxPatch((LX + 4.65, LY - 0.070), 0.14, 0.140,
        boxstyle="round,pad=0.01", fc=C_REF, ec="#004D40", lw=0.6, zorder=6))
    t(LX + 4.83, LY, "RefineNet block", fs=5.4, ha="left", va="center")

    # Shared offline sample
    ax.add_patch(FancyBboxPatch((LX + 5.95, LY - 0.070), 0.14, 0.140,
        boxstyle="round,pad=0.01", fc="#EDE7F6", ec=C_MASK, lw=0.8, zorder=6))
    t(LX + 6.13, LY, "Shared (offline)", fs=5.4, ha="left", va="center")

    plt.tight_layout(pad=0.08)
    out = OUT / "fig1_system.pdf"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.savefig(OUT / "fig1_system.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Fig 1 saved -> {out}")


# ─────────────────────────────────────────────────────────────────────
# FIGURE 2 – Importance score map + selected positions
# ─────────────────────────────────────────────────────────────────────

def make_fig2():
    print("Loading indoor training data for Fig 2 ...", flush=True)
    raw = loadmat(DATA / "DATA_Htrainin.mat")["HT"]
    train = np.asarray(raw[:100000], dtype=np.float32).reshape(-1, 2, 32, 32)

    mu    = train.mean(axis=0)
    score = np.mean(np.abs(train - mu[None]), axis=0)   # (2, 32, 32)
    score_avg = score.mean(axis=0)                       # (32, 32)

    plt.rcParams.update({"font.size": 11})               # global larger font

    fig, axes = plt.subplots(1, 5, figsize=(10, 2.6))
    cmap = "hot"

    # Panel 0: average importance score map
    im = axes[0].imshow(score_avg, cmap=cmap, aspect="auto")
    axes[0].set_title("Importance\nScore $\\mathbf{S}$", fontsize=11, pad=4)
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel 1: sample original CSI (channel 0, abs value)
    axes[1].imshow(np.abs(train[0, 0]), cmap="viridis", aspect="auto")
    axes[1].set_title("Original CSI\n(sample, ch0)", fontsize=11, pad=4)

    # Panels 2–4: selected positions for three compression ratios
    configs = [("1/16", 256), ("1/32", 128), ("1/64", 64)]
    for ax_idx, (ratio_str, k) in enumerate(configs):
        mask = np.zeros(32 * 32, dtype=np.uint8)
        for ch in range(2):
            flat = score[ch].ravel()
            top_k = np.argpartition(flat, -k)[-k:]
            mask[top_k] = 1
        mask2d = mask.reshape(32, 32)

        highlight = np.zeros((32, 32, 4), dtype=np.float32)
        highlight[mask2d == 1] = [0.2, 0.8, 0.2, 0.65]   # green overlay

        axes[ax_idx + 2].imshow(score_avg, cmap="hot", aspect="auto",
                                vmin=0, vmax=score_avg.max())
        axes[ax_idx + 2].imshow(highlight, aspect="auto")
        axes[ax_idx + 2].set_title(
            f"Selected ($\\gamma={ratio_str}$)\n$k={k}$ per ch",
            fontsize=11, pad=4)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle("Indoor: Importance Score and Selected Positions",
                 fontsize=12, fontweight="bold", y=1.04)
    plt.tight_layout(pad=0.6)
    out = OUT / "fig2_scores.pdf"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.savefig(OUT / "fig2_scores.png", dpi=200, bbox_inches="tight")
    plt.close()
    plt.rcParams.update({"font.size": plt.rcParamsDefault["font.size"]})
    print(f"Fig 2 saved -> {out}")


# ─────────────────────────────────────────────────────────────────────
# FIGURE 3 – NMSE vs FLOPs comparison (two subplots: indoor, outdoor)
# ─────────────────────────────────────────────────────────────────────

RESULTS = {
    # (scenario, ratio): {method: (nmse, flops)}
    ("indoor", "1/4"):  {
        "CsiNet":   (-44.27, 10.83),
        "CsiNet+":  (-47.86, 71.58),
        "Sobel":    (-37.45,  2.07),
        "Proposed": (-46.46, 10.83),
    },
    ("indoor", "1/16"): {
        "CsiNet":   (-36.43,  7.68),
        "CsiNet+":  (-39.59, 68.44),
        "Sobel":    (-35.99,  1.47),
        "Proposed": (-38.94,  1.92),
    },
    ("indoor", "1/32"): {
        "CsiNet":   (-34.95,  7.16),
        "CsiNet+":  (-36.13, 67.91),
        "Sobel":    (-34.49,  1.37),
        "Proposed": (-34.82,  1.01),
    },
    ("indoor", "1/64"): {
        "CsiNet":   (-32.52,  6.90),
        "CsiNet+":  (-33.70, 67.65),
        "Sobel":    (-31.65,  1.32),
        "Proposed": (-32.00,  0.43),
    },
    ("outdoor", "1/4"):  {
        "CsiNet":   (-34.46, 10.83),
        "CsiNet+":  (-35.54, 71.58),
        "Sobel":    (-33.86,  6.09),
        "Proposed": (-34.26, 10.83),
    },
    ("outdoor", "1/16"): {
        "CsiNet":   (-29.43,  7.68),
        "CsiNet+":  (-30.45, 68.44),
        "Sobel":    (-29.53,  4.32),
        "Proposed": (-29.45,  1.92),
    },
    ("outdoor", "1/32"): {
        "CsiNet":   (-28.01,  7.16),
        "CsiNet+":  (-26.90, 67.91),
        "Sobel":    (-27.28,  4.03),
        "Proposed": (-26.85,  1.01),
    },
    ("outdoor", "1/64"): {
        "CsiNet":   (-26.23,  6.90),
        "CsiNet+":  (-27.00, 67.65),
        "Sobel":    (-26.57,  3.88),
        "Proposed": (-26.58,  0.43),
    },
}

RATIOS = ["1/4", "1/16", "1/32", "1/64"]
RATIO_LABELS = [r"$\gamma=1/4$", r"$\gamma=1/16$", r"$\gamma=1/32$", r"$\gamma=1/64$"]
METHODS = ["CsiNet", "CsiNet+", "Sobel", "Proposed"]

STYLE = {
    "CsiNet":   dict(color="#1565C0", marker="s", ls="-",  ms=7, lw=1.4, zorder=3),
    "CsiNet+":  dict(color="#6A1B9A", marker="D", ls="-",  ms=7, lw=1.4, zorder=3),
    "Sobel":    dict(color="#E65100", marker="^", ls="--", ms=7, lw=1.2, zorder=2),
    "Proposed": dict(color="#1B5E20", marker="o", ls="-",  ms=9, lw=2.0, zorder=4),
}


def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), sharey=False)

    for col, scenario in enumerate(["indoor", "outdoor"]):
        ax = axes[col]
        for method in METHODS:
            nmse_vals, flops_vals = [], []
            for ratio in RATIOS:
                d = RESULTS[(scenario, ratio)]
                nmse_vals.append(d[method][0])
                flops_vals.append(d[method][1])
            s = STYLE[method]
            ax.plot(flops_vals, nmse_vals,
                    label=method,
                    color=s["color"], marker=s["marker"],
                    ls=s["ls"], ms=s["ms"], lw=s["lw"], zorder=s["zorder"])
            # Annotate compression ratio next to proposed method
            if method == "Proposed":
                for ratio_str, f, n in zip(RATIO_LABELS, flops_vals, nmse_vals):
                    ax.annotate(ratio_str, (f, n),
                                textcoords="offset points",
                                xytext=(5, 2), fontsize=9,
                                color=s["color"])

        ax.set_xscale("log")
        ax.set_xlabel("FLOPs (millions)", fontsize=12)
        ax.set_ylabel("NMSE (dB)", fontsize=12)
        ax.set_title(f"{'Indoor (5.3 GHz)' if scenario=='indoor' else 'Outdoor (300 MHz)'}",
                     fontsize=13, fontweight="bold")
        ax.grid(True, which="both", ls=":", alpha=0.5)
        ax.tick_params(labelsize=11)

    # shared legend below
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5,
               fontsize=11, framealpha=0.9,
               bbox_to_anchor=(0.5, -0.10))

    plt.suptitle("NMSE vs. FLOPs — Compression Ratio Trade-off",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout(pad=1.0)
    out = OUT / "fig3_nmse_flops.pdf"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.savefig(OUT / "fig3_nmse_flops.png", dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Fig 3 saved -> {out}")


# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("All figures done.")
