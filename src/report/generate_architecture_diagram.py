"""Generate a publication-grade block diagram of the proposed Compact Student SLM
for Indic Climate Stance Detection, styled cleanly after the academic reference layout.

Outputs:
    assets/figures/proposed_architecture_diagram.png (300 DPI)
    assets/figures/proposed_architecture_diagram.svg (Vector)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "assets" / "figures"


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str = "#475569",
    lw: float = 1.2,
    fontsize: float = 9.0,
    fontweight: str = "bold",
    textcolor: str = "#0F172A",
    rounding: float = 0.08,
    linestyle: str = "-",
    zorder: int = 3,
):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=textcolor,
        zorder=zorder + 1,
        linespacing=1.25,
    )
    return box


def draw_arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#334155",
    lw: float = 1.4,
    rad: float = 0.0,
    style: str = "-|>",
    linestyle: str = "-",
    zorder: int = 4,
):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=12,
        linewidth=lw,
        color=color,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def build_diagram() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15.5, 7.8), dpi=300)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Title bar
    ax.text(
        7.75,
        7.48,
        "Proposed Architecture: LoRA-Adapted & Knowledge-Distilled Compact Student SLM for Indic Climate Stance",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )

    # ---------------------------------------------------------
    # 1. Input Social Media Text Box (Far Left)
    # ---------------------------------------------------------
    draw_box(
        ax,
        0.25,
        3.35,
        1.75,
        1.45,
        "Indic Social Media\nInput Text\n\n(Hindi / Bengali /\nHinglish / Banglish)",
        facecolor="#F1F5F9",
        edgecolor="#64748B",
        fontsize=8.2,
        fontweight="bold",
        rounding=0.1,
    )

    # ---------------------------------------------------------
    # 2. LP: Linguistic Preprocessing (Vertical Pastel Blue)
    # ---------------------------------------------------------
    draw_box(
        ax,
        2.35,
        3.25,
        0.65,
        1.65,
        "LP",
        facecolor="#DBEAFE",
        edgecolor="#3B82F6",
        fontsize=10.5,
        rounding=0.06,
    )
    ax.text(
        2.675,
        2.92,
        "NFKC + Negation\n& Script Guard",
        ha="center",
        va="top",
        fontsize=7.3,
        color="#475569",
    )
    draw_arrow(ax, 2.04, 4.08, 2.31, 4.08)

    # ---------------------------------------------------------
    # 3. TOK: MuRIL WordPiece Tokenizer (Vertical Pastel Slate/Teal)
    # ---------------------------------------------------------
    draw_box(
        ax,
        3.35,
        3.25,
        0.75,
        1.65,
        "TOK",
        facecolor="#E0F2FE",
        edgecolor="#0284C7",
        fontsize=10.0,
        rounding=0.06,
    )
    ax.text(
        3.725,
        2.92,
        "MuRIL Vocab\n197K (L≤64)",
        ha="center",
        va="top",
        fontsize=7.3,
        color="#475569",
    )
    draw_arrow(ax, 3.04, 4.08, 3.31, 4.08)

    # ---------------------------------------------------------
    # 4. TOP BRANCH: Offline 12-Layer MuRIL Teacher (Training KD)
    # ---------------------------------------------------------
    teacher_group = FancyBboxPatch(
        (4.55, 5.38),
        5.85,
        1.70,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#F8FAFC",
        edgecolor="#94A3B8",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(teacher_group)
    ax.text(
        7.475,
        6.92,
        "Offline Teacher Knowledge Distillation Path (Training Only)",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#475569",
    )

    draw_box(
        ax,
        4.75,
        5.72,
        2.35,
        0.92,
        "MuRIL Teacher (12 Layers)\n237.8M Params + LoRA (r=8)",
        facecolor="#E2E8F0",
        edgecolor="#64748B",
        fontsize=8.2,
    )

    # Teacher Soft Targets Pill (mirrors S_m at top of sample diagram)
    st_pill = FancyBboxPatch(
        (7.55, 5.70),
        1.35,
        1.02,
        boxstyle="round,pad=0.03,rounding_size=0.12",
        facecolor="#F0F9FF",
        edgecolor="#0284C7",
        linewidth=1.2,
        linestyle="--",
        zorder=2,
    )
    ax.add_patch(st_pill)
    draw_box(ax, 7.72, 6.40, 1.00, 0.23, "0.88 (F)", "#DDD6FE", "#7C3AED", fontsize=7.2, fontweight="bold", rounding=0.04)
    draw_box(ax, 7.72, 6.10, 1.00, 0.23, "0.08 (A)", "#FED7AA", "#EA580C", fontsize=7.2, fontweight="bold", rounding=0.04)
    draw_box(ax, 7.72, 5.80, 1.00, 0.23, "0.04 (N)", "#FDE68A", "#D97706", fontsize=7.2, fontweight="bold", rounding=0.04)
    ax.text(8.22, 5.60, r"Soft Targets $S_T$ ($T=2$)", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#0369A1")

    draw_box(
        ax,
        9.22,
        5.75,
        1.00,
        0.85,
        "KD\nLoss\n" + r"$\mathcal{L}_{KL}$",
        facecolor="#FCE7F3",
        edgecolor="#DB2777",
        fontsize=8.2,
    )

    draw_arrow(ax, 3.725, 4.94, 4.71, 6.18, rad=-0.18, color="#64748B", linestyle="--")
    draw_arrow(ax, 7.14, 6.18, 7.51, 6.18, color="#64748B")
    draw_arrow(ax, 8.94, 6.18, 9.18, 6.18, color="#64748B")

    # ---------------------------------------------------------
    # 5. MAIN STUDENT BRANCH: 4-Layer Pruned Encoder (Stacked Layers)
    # ---------------------------------------------------------
    student_group = FancyBboxPatch(
        (4.55, 3.05),
        3.40,
        2.05,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#FAFAFA",
        edgecolor="#94A3B8",
        linewidth=1.1,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(student_group)
    ax.text(
        6.25,
        4.92,
        "4-Layer Depth-Pruned MuRIL Student\n(180.9M Frozen Base + LoRA)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#1E293B",
    )

    # Stacked feature/layer blocks (mirrors F_2, F_3, F_4 in sample diagram)
    layer_colors = [
        ("#FEF3C7", "#D97706", r"$L_1$"),
        ("#FFEDD5", "#EA580C", r"$L_2$"),
        ("#DCFCE7", "#16A34A", r"$L_3$"),
        ("#DBEAFE", "#2563EB", r"$L_4$"),
    ]
    for idx, (fc, ec, lbl) in enumerate(layer_colors):
        lx = 4.82 + idx * 0.72
        ly = 3.30 + idx * 0.05
        lh = 1.25 - idx * 0.05
        draw_box(ax, lx, ly, 0.56, lh, lbl, facecolor=fc, edgecolor=ec, fontsize=9.2, rounding=0.05)
        if idx < 3:
            draw_arrow(ax, lx + 0.57, 3.95, lx + 0.70, 3.95, lw=1.1)

    draw_arrow(ax, 4.14, 4.08, 4.78, 4.08)

    # ---------------------------------------------------------
    # 6. BOTTOM ZOOMED INSET: LoRA Attention Mechanism (Orange Dashed)
    # ---------------------------------------------------------
    lora_inset = FancyBboxPatch(
        (3.30, 0.72),
        5.45,
        1.72,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#FFF7ED",
        edgecolor="#F59E0B",
        linewidth=1.3,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(lora_inset)
    ax.text(
        6.025,
        2.27,
        "Inside Each Layer: LoRA Attention (r=8, α=16, 100.6K Trainable Params)",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#9A3412",
    )

    draw_box(ax, 3.60, 1.22, 0.85, 0.62, "Hidden\n" + r"$h_{in}$", "#F1F5F9", "#64748B", fontsize=7.8)
    draw_box(ax, 4.85, 1.50, 1.32, 0.45, "Frozen Base\n" + r"$W_0 \in \{Q, V\}$", "#E2E8F0", "#475569", fontsize=7.6)
    draw_box(ax, 4.85, 0.88, 1.32, 0.48, "LoRA Bypass\n" + r"$B \cdot A$ (r=8)", "#FED7AA", "#EA580C", fontsize=7.6)
    draw_box(ax, 6.55, 1.22, 0.55, 0.55, r"$+$" + "\nAdd", "#FEF08A", "#CA8A04", fontsize=7.8)
    draw_box(ax, 7.45, 1.18, 0.98, 0.65, "FFN &\nLayerNorm", "#DCFCE7", "#16A34A", fontsize=7.8)

    draw_arrow(ax, 4.48, 1.60, 4.82, 1.72, lw=1.1)
    draw_arrow(ax, 4.48, 1.44, 4.82, 1.14, lw=1.1, color="#EA580C")
    draw_arrow(ax, 6.20, 1.72, 6.52, 1.56, lw=1.1)
    draw_arrow(ax, 6.20, 1.14, 6.52, 1.42, lw=1.1, color="#EA580C")
    draw_arrow(ax, 7.13, 1.50, 7.42, 1.50, lw=1.1)

    # Curved callout arrow from L3/L4 down to inset (mirrors sample diagram!)
    draw_arrow(ax, 6.45, 3.25, 6.08, 2.50, rad=-0.28, color="#B45309", lw=1.4)

    # ---------------------------------------------------------
    # 7. MP: Mean Pooling & SH: Stance Head (Center-Right)
    # ---------------------------------------------------------
    draw_box(
        ax,
        8.35,
        3.25,
        0.75,
        1.65,
        "MP",
        facecolor="#DBEAFE",
        edgecolor="#2563EB",
        fontsize=10.5,
        rounding=0.06,
    )
    ax.text(
        8.725,
        3.02,
        "Mean Pooling\n" + r"$\mathbb{R}^{L\times 768}\to\mathbb{R}^{768}$",
        ha="center",
        va="top",
        fontsize=7.2,
        color="#475569",
    )
    draw_arrow(ax, 7.99, 4.08, 8.31, 4.08)

    draw_box(
        ax,
        9.45,
        3.25,
        1.20,
        1.65,
        "SH\n\nLinear\n(768 → 3)\n+ Softmax",
        facecolor="#FCE7F3",
        edgecolor="#DB2777",
        fontsize=8.3,
        rounding=0.06,
    )
    ax.text(
        10.05,
        3.02,
        "Dropout (p=0.1)\nStance Head",
        ha="center",
        va="top",
        fontsize=7.2,
        color="#475569",
    )
    draw_arrow(ax, 9.14, 4.08, 9.41, 4.08)

    # Connect Teacher KL loss down to Stance Head logits
    draw_arrow(ax, 9.75, 5.71, 9.95, 4.95, color="#DB2777", linestyle="--", lw=1.3)
    ax.text(
        11.20,
        5.26,
        r"$\mathcal{L}_{total} = 0.5\mathcal{L}_{CE} + 0.5 T^2\mathcal{L}_{KL}$",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#9D174D",
        fontweight="bold",
    )

    # ---------------------------------------------------------
    # 8. Output Probability Vector S & Explainability IG (Far Right)
    # ---------------------------------------------------------
    # Student Logits/Probs Pill S (mirrors S on far right of sample diagram)
    s_pill = FancyBboxPatch(
        (11.15, 3.25),
        1.65,
        1.65,
        boxstyle="round,pad=0.03,rounding_size=0.12",
        facecolor="#F0F9FF",
        edgecolor="#0284C7",
        linewidth=1.3,
        linestyle="--",
        zorder=2,
    )
    ax.add_patch(s_pill)
    draw_box(ax, 11.33, 4.38, 1.28, 0.36, "FAVOUR: 0.96", "#DCFCE7", "#16A34A", fontsize=7.8)
    draw_box(ax, 11.33, 3.88, 1.28, 0.36, "AGAINST: 0.03", "#FEE2E2", "#DC2626", fontsize=7.8)
    draw_box(ax, 11.33, 3.38, 1.28, 0.36, "NONE: 0.01", "#F1F5F9", "#64748B", fontsize=7.8)
    ax.text(11.975, 3.05, r"Output Stance $S$", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#0369A1")

    draw_arrow(ax, 10.69, 4.08, 11.11, 4.08)

    # Optional Integrated Gradients Explainability Module
    draw_box(
        ax,
        13.25,
        3.35,
        1.95,
        1.45,
        "IG\n\nIntegrated Gradients\n(Optional Attribution)\n\nTop-10 Token Impact\nScores (16 Steps)",
        facecolor="#ECFDF5",
        edgecolor="#10B981",
        fontsize=8.0,
        rounding=0.1,
    )
    draw_arrow(ax, 12.84, 4.08, 13.21, 4.08, linestyle="--", color="#059669")

    # ---------------------------------------------------------
    # 9. Bottom Legend (Mirrors sample diagram's legend grid)
    # ---------------------------------------------------------
    legend_items = [
        (9.10, 2.00, "LP", "#DBEAFE", "#3B82F6", "Linguistic Preprocessing"),
        (9.10, 1.40, "TOK", "#E0F2FE", "#0284C7", "MuRIL Tokenizer (197K)"),
        (9.10, 0.80, "MP", "#DBEAFE", "#2563EB", "Mask-Aware Mean Pooling"),
        (12.20, 2.00, "LoRA", "#FED7AA", "#EA580C", "Low-Rank Adaptation (r=8)"),
        (12.20, 1.40, "SH / KD", "#FCE7F3", "#DB2777", "Stance Head & KL Loss"),
        (12.20, 0.80, "IG", "#ECFDF5", "#10B981", "Integrated Gradients"),
    ]
    for lx, ly, code, fc, ec, desc in legend_items:
        draw_box(ax, lx, ly, 0.82, 0.42, code, facecolor=fc, edgecolor=ec, fontsize=7.6, rounding=0.05)
        ax.text(lx + 0.94, ly + 0.21, desc, ha="left", va="center", fontsize=8.1, color="#1E293B")

    plt.tight_layout(pad=0.3)
    png_path = OUT_DIR / "proposed_architecture_diagram.png"
    svg_path = OUT_DIR / "proposed_architecture_diagram.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"[+] Architecture diagram saved to:\n    {png_path}\n    {svg_path}")


if __name__ == "__main__":
    build_diagram()
