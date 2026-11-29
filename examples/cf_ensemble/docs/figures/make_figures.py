"""Draw the figures of 01-cf-ensemble-and-tabpfn.md as SVG, the format the document uses.

Run from anywhere:  python make_figures.py
Add --png to also write PNG copies, for checking the drawings in an image viewer.

The prediction matrix is a made-up example: 4 base classifiers, 8 instances, the first 5 labeled.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).parent

CTX_FILL, CTX_EDGE = "#dbe9f6", "#2b6cb0"  # labeled instances / context rows
TGT_FILL, TGT_EDGE = "#fde8d4", "#c05621"  # unlabeled instances / target rows
CLF_FILL, CLF_EDGE = "#e6f4ea", "#2f855a"  # classifiers
UNK_FILL, MUTED = "#e6e6e6", "#f2f2f2"
INK, GREY, NO = "#222222", "#555555", "#c53030"

# R: classifiers x instances, each entry a predicted probability of class 1
R = np.array([
    [0.91, 0.12, 0.78, 0.30, 0.22, 0.85, 0.40, 0.15],
    [0.84, 0.25, 0.66, 0.41, 0.18, 0.72, 0.55, 0.20],
    [0.70, 0.35, 0.81, 0.20, 0.30, 0.64, 0.35, 0.28],
    [0.95, 0.08, 0.59, 0.52, 0.10, 0.90, 0.48, 0.12],
])
LABELS = ["1", "0", "1", "0", "0", "?", "?", "?"]
M, N, N_LAB = 4, 8, 5
K = 2  # latent dimension drawn


def new_ax(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name):
    for ext in ("svg", "png") if "--png" in sys.argv else ("svg",):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=150, facecolor="white")
    plt.close(fig)


def arrow(ax, a, b, colour=INK, rad=0.0, lw=1.4, ls="-"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=colour, lw=lw, ls=ls,
                connectionstyle=f"arc3,rad={rad}", shrinkA=3, shrinkB=3, mutation_scale=13))


def inst_colour(j):
    return (CTX_FILL, CTX_EDGE) if j < N_LAB else (TGT_FILL, TGT_EDGE)


# 1. CF-ensemble's matrix and its factorization -------------------------------------------------------
def fig_cf_matrix():
    fig, ax = new_ax(13.0, 4.6)
    cw, ch = 0.62, 0.48
    # R with the label row
    for j in range(N):
        fill, edge = inst_colour(j)
        ax.text((j + 0.5) * cw, 0.08, f"i{j + 1}", ha="center", va="bottom", fontsize=9, color=edge)
        for u in range(M):
            ax.add_patch(Rectangle((j * cw, -(u + 1) * ch), cw, ch, facecolor=fill, edgecolor="white", lw=1.5))
            ax.text((j + 0.5) * cw, -(u + 0.5) * ch, f"{R[u, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color=INK)
        ly = -(M + 1) * ch - 0.15
        face = "white" if j < N_LAB else UNK_FILL
        ax.add_patch(Rectangle((j * cw, ly), cw, ch, facecolor=face, edgecolor=edge, lw=1.2))
        ax.text((j + 0.5) * cw, ly + ch / 2, LABELS[j], ha="center", va="center", fontsize=10, color=edge,
                fontweight="bold")
    for u in range(M):
        ax.text(-0.1, -(u + 0.5) * ch, f"classifier {u + 1}", ha="right", va="center", fontsize=9, color=CLF_EDGE)
    ax.text(-0.1, -(M + 1) * ch - 0.15 + ch / 2, "label", ha="right", va="center", fontsize=9, color=INK)
    ax.text(N_LAB * cw / 2, 0.45, "labeled instances", ha="center", va="bottom", fontsize=9.5, color=CTX_EDGE)
    ax.text((N_LAB + N) * cw / 2, 0.45, "test instances", ha="center", va="bottom", fontsize=9.5, color=TGT_EDGE)
    ax.text(N * cw / 2, 1.0, "R: m x n predicted probabilities, plus the labels", ha="center", va="bottom",
            fontsize=10.5, fontweight="bold", color=INK)
    ax.text(N * cw / 2, -(M + 2) * ch - 0.35, "base classifiers predict on every instance;\nthe test labels are masked",
            ha="center", va="top", fontsize=9, color=GREY)

    # the factorization: R is approximated by X transposed (m x k) times Y (k x n)
    x0 = N * cw + 1.5
    ax.text(x0 - 0.5, -M * ch / 2, "≈", ha="center", va="center", fontsize=20, color=INK)
    for u in range(M):
        for c in range(K):
            ax.add_patch(Rectangle((x0 + c * cw, -(u + 1) * ch), cw, ch, facecolor=CLF_FILL, edgecolor="white", lw=1.5))
        ax.text(x0 + K * cw + 0.05, -(u + 0.5) * ch, "", fontsize=8)
    ax.add_patch(Rectangle((x0, -M * ch), K * cw, M * ch, fill=False, edgecolor=CLF_EDGE, lw=1.3))
    ax.text(x0 + K * cw / 2, 0.08, "X transposed", ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            color=CLF_EDGE)
    ax.text(x0 + K * cw / 2, -M * ch - 0.12, "m x k\none vector per\nclassifier", ha="center", va="top",
            fontsize=8.5, color=GREY)
    ax.text(x0 + K * cw + 0.3, -M * ch / 2, "x", ha="center", va="center", fontsize=14, color=INK)
    y0 = x0 + K * cw + 0.6
    for j in range(N):
        fill, edge = inst_colour(j)
        for c in range(K):
            ax.add_patch(Rectangle((y0 + j * cw, -(c + 1) * ch - 0.48), cw, ch, facecolor=fill, edgecolor="white",
                                   lw=1.5))
        ax.text(y0 + (j + 0.5) * cw, -0.4, f"i{j + 1}", ha="center", va="bottom", fontsize=8.5, color=edge)
    ax.add_patch(Rectangle((y0, -K * ch - 0.48), N * cw, K * ch, fill=False, edgecolor=INK, lw=1.3))
    ax.text(y0 + N * cw / 2, 0.08, "Y", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(y0 + N * cw / 2, -K * ch - 0.6, "k x n: one vector per instance,\nthe test instances' vectors fitted too",
            ha="center", va="top", fontsize=8.5, color=GREY)
    ax.text(y0 + N * cw / 2, -(M + 2) * ch - 0.35,
            "each entry of R is fitted by the dot product of\none classifier vector and one instance vector",
            ha="center", va="top", fontsize=9, color=GREY)
    ax.set_xlim(-1.9, y0 + N * cw + 0.3)
    ax.set_ylim(-(M + 2) * ch - 1.1, 1.5)
    save(fig, "fig1_cf_matrix")


# 2. Free vectors versus computed vectors ------------------------------------------------------------
def fig_cold_start():
    fig, ax = new_ax(13.0, 4.4)
    cw, ch = 0.55, 0.45
    # left: Y as free parameters, a new instance has no column
    ax.text(2.6, 1.05, "CF-ensemble: one fitted vector per instance", ha="center", va="bottom", fontsize=10.5,
            fontweight="bold", color=INK)
    for j in range(N + 1):
        new = j == N
        fill, edge = inst_colour(min(j, N - 1))
        if new:
            fill, edge = "white", NO
        for c in range(K):
            ax.add_patch(Rectangle((j * cw, -(c + 1) * ch), cw, ch, facecolor=fill, edgecolor=edge if new else "white",
                                   lw=1.5, ls="--" if new else "-"))
            if new:
                ax.text((j + 0.5) * cw, -(c + 0.5) * ch, "?", ha="center", va="center", fontsize=10, color=NO,
                        fontweight="bold")
        ax.text((j + 0.5) * cw, 0.08, "new" if new else f"i{j + 1}", ha="center", va="bottom", fontsize=8.5,
                color=edge)
    ax.text(N * cw / 2, -K * ch - 0.15,
            "Y: 2 numbers per instance, found by optimization\nonly for the instances present when it ran",
            ha="center", va="top", fontsize=9, color=GREY)
    ax.text((N + 0.5) * cw, -K * ch - 0.75,
            "a new instance has no vector:\nthe cold start. Fold-in fits one\nby least squares from X alone",
            ha="center", va="top", fontsize=9, color=NO)

    # right: nanoTabPFN computes the vector from the instance's own entries
    x0 = 7.6
    ax.text(x0 + 3.0, 1.05, "nanoTabPFN: every vector computed from the row", ha="center", va="bottom",
            fontsize=10.5, fontweight="bold", color=INK)
    rows = [("i1", 0, R[:, 0]), ("new", None, np.array([0.62, 0.70, 0.55, 0.66]))]
    for k, (name, j, vals) in enumerate(rows):
        yy = -k * 1.25
        fill, edge = (CTX_FILL, CTX_EDGE) if j is not None else ("white", TGT_EDGE)
        ax.text(x0 - 0.1, yy - ch / 2, name, ha="right", va="center", fontsize=9, color=edge)
        for c in range(M):
            ax.add_patch(Rectangle((x0 + c * cw, yy - ch), cw, ch, facecolor=fill, edgecolor=edge, lw=1.0))
            ax.text(x0 + (c + 0.5) * cw, yy - ch / 2, f"{vals[c]:.2f}", ha="center", va="center", fontsize=8,
                    color=INK)
        bx = x0 + M * cw + 0.6
        ax.add_patch(FancyBboxPatch((bx, yy - ch - 0.02), 1.5, ch + 0.04, boxstyle="round,pad=0.04",
                                    facecolor="white", edgecolor=INK, lw=1.2))
        ax.text(bx + 0.75, yy - ch / 2, "same pretrained\nnetwork", ha="center", va="center", fontsize=8, color=INK)
        arrow(ax, (x0 + M * cw + 0.05, yy - ch / 2), (bx - 0.02, yy - ch / 2))
        vx = bx + 2.1
        for c in range(K):
            ax.add_patch(Rectangle((vx + c * cw, yy - ch), cw, ch, facecolor=fill, edgecolor=edge, lw=1.0))
        arrow(ax, (bx + 1.55, yy - ch / 2), (vx - 0.02, yy - ch / 2))
    ax.text(x0 + 3.0, -2.4,
            "a new instance is handled like any other: its vector is a\nfunction of its entries and the context, so there is no cold start",
            ha="center", va="top", fontsize=9, color=GREY)
    ax.set_xlim(-0.3, x0 + 6.4)
    ax.set_ylim(-3.2, 1.5)
    save(fig, "fig2_fitted_vs_computed")


# 3. The same data as nanoTabPFN's table ------------------------------------------------------------
def fig_transpose():
    fig, ax = new_ax(8.5, 5.4)
    cw, ch = 0.95, 0.46
    cols = [f"clf {u + 1}" for u in range(M)] + ["y"]
    for c, name in enumerate(cols):
        ax.text((c + 0.5) * cw, 0.08, name, ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                color=CLF_EDGE if c < M else INK)
    for j in range(N):
        fill, edge = inst_colour(j)
        role = "context" if j < N_LAB else "target"
        ax.text(-0.1, -(j + 0.5) * ch, f"i{j + 1}  ({role})", ha="right", va="center", fontsize=9, color=edge)
        for c in range(M + 1):
            face = fill if c < M else ("white" if j < N_LAB else UNK_FILL)
            ax.add_patch(Rectangle((c * cw, -(j + 1) * ch), cw, ch, facecolor=face, edgecolor=edge, lw=1.0))
            text = f"{R[c, j]:.2f}" if c < M else ("+1" if LABELS[j] == "1" else "-1" if LABELS[j] == "0" else "0")
            ax.text((c + 0.5) * cw, -(j + 0.5) * ch, text, ha="center", va="center", fontsize=9, color=INK)
    ax.text((M + 1) * cw + 0.25, -(N_LAB / 2) * ch, "labels given:\n1 -> +1, 0 -> -1", ha="left", va="center",
            fontsize=9, color=CTX_EDGE)
    ax.text((M + 1) * cw + 0.25, -(N_LAB + 1.5) * ch, "test labels\nmasked: 0", ha="left", va="center",
            fontsize=9, color=TGT_EDGE)
    ax.text((M + 1) * cw / 2, 0.55, "R transposed, as nanoTabPFN would read it", ha="center", va="bottom",
            fontsize=10.5, fontweight="bold", color=INK)
    ax.text((M + 1) * cw / 2, -N * ch - 0.2,
            "rows = instances, feature columns = base classifiers, last column = the label",
            ha="center", va="top", fontsize=9, color=GREY)
    ax.set_xlim(-2.4, (M + 1) * cw + 1.9)
    ax.set_ylim(-N * ch - 0.75, 1.0)
    save(fig, "fig3_same_table")


# 4. Inductive versus transductive rows step ----------------------------------------------------------
def fig_masks():
    fig, ax = new_ax(12.0, 4.8)
    cw, ch = 0.55, 0.45
    rows = ["context 1", "context 2", "context 3", "context 4", "target 1", "target 2"]
    short = ["c1", "c2", "c3", "c4", "t1", "t2"]
    nt = 4
    panels = ((0.0, True, "inductive: attn_datapoints(h, labeled, labeled)"),
              (6.8, False, "transductive: attn_datapoints(h, h, h)"))
    for x0, block, title in panels:
        for r in range(6):
            redge = CTX_EDGE if r < nt else TGT_EDGE
            ax.text(x0 - 0.1, -(r + 0.5) * ch, rows[r], ha="right", va="center", fontsize=9, color=redge)
            for c in range(6):
                blocked = block and c >= nt
                if blocked:
                    face, hatch = MUTED, "xx"
                else:
                    face, hatch = (CTX_FILL if c < nt else TGT_FILL), None
                ax.add_patch(Rectangle((x0 + c * cw, -(r + 1) * ch), cw, ch, facecolor=face, edgecolor="white",
                                       lw=1.5, hatch=hatch))
                ax.text(x0 + (c + 0.5) * cw, -(r + 0.5) * ch, "" if blocked else "read", ha="center",
                        va="center", fontsize=7.5, color=GREY)
        for c in range(6):
            ax.text(x0 + (c + 0.5) * cw, 0.06, short[c], ha="center", va="bottom", fontsize=9,
                    color=CTX_EDGE if c < nt else TGT_EDGE)
        ax.text(x0 + 3 * cw, 0.5, "sources", ha="center", va="bottom", fontsize=9, color=GREY)
        ax.text(x0 + 3 * cw, 0.85, title, ha="center", va="bottom", fontsize=10, fontweight="bold", color=INK,
                family="monospace")
        ax.text(x0 - 1.5, -3 * ch, "readers", ha="center", va="center", rotation=90, fontsize=9, color=GREY)
    ax.text(0.0 + 3 * cw, -6 * ch - 0.2,
            "target 1's prediction depends on:\nthe context rows and its own row\n\n"
            "the same at any test-set size;\none target can be scored alone",
            ha="center", va="top", fontsize=9, color=INK)
    ax.text(6.8 + 3 * cw, -6 * ch - 0.2,
            "target 1's prediction depends on:\nthe context rows and every target row\n\n"
            "changes with the test set; no test label\nis used, only the test rows' features",
            ha="center", va="top", fontsize=9, color=INK)
    ax.set_xlim(-2.1, 6.8 + 6 * cw + 0.8)
    ax.set_ylim(-6 * ch - 1.6, 1.4)
    save(fig, "fig4_inductive_vs_transductive")


HID_FILL, HID_EDGE = "#ece4f7", "#6b46c1"  # labeled instances whose label is hidden for one episode
LBL_FILL, LBL_EDGE = "#f3e8ff", "#6b46c1"  # the label row and its vector

# made-up classifier vectors (k = 2) and confidence weights for fig 5
XV = np.array([[0.9, 0.3], [0.7, 0.5], [0.5, 0.6], [1.0, 0.1]])
CV = np.array([1.0, 0.8, 0.6, 1.0])


# 5. Fold-in: one instance's vector from its column, with the classifier vectors fixed ------------------
def fig_fold_in():
    fig, ax = new_ax(12.5, 4.4)
    cw, ch = 0.75, 0.5
    j = 6  # instance i7, a test instance
    heads = [("x_u, k = 2 numbers", 0, 2, CLF_EDGE), ("r_ui", 2.4, 1, TGT_EDGE), ("c_ui", 3.6, 1, GREY)]
    for name, c0, width, colour in heads:
        ax.text((c0 + width / 2) * cw, 0.1, name, ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                color=colour)
    for u in range(M):
        yy = -(u + 1) * ch
        ax.text(-0.1, yy + ch / 2, f"classifier {u + 1}", ha="right", va="center", fontsize=9, color=CLF_EDGE)
        for c in range(2):
            ax.add_patch(Rectangle((c * cw, yy), cw, ch, facecolor=CLF_FILL, edgecolor="white", lw=1.5))
            ax.text((c + 0.5) * cw, yy + ch / 2, f"{XV[u, c]:.1f}", ha="center", va="center", fontsize=9)
        ax.add_patch(Rectangle((2.4 * cw, yy), cw, ch, facecolor=TGT_FILL, edgecolor="white", lw=1.5))
        ax.text(2.9 * cw, yy + ch / 2, f"{R[u, j]:.2f}", ha="center", va="center", fontsize=9)
        ax.add_patch(Rectangle((3.6 * cw, yy), cw, ch, facecolor=MUTED, edgecolor="white", lw=1.5))
        ax.text(4.1 * cw, yy + ch / 2, f"{CV[u]:.1f}", ha="center", va="center", fontsize=9)
    ax.text(2.3 * cw, 0.75, f"instance i{j + 1}: one row per classifier", ha="center", va="bottom", fontsize=10.5,
            fontweight="bold", color=INK)
    ax.text(2.3 * cw, -M * ch - 0.2,
            "fixed: the classifier vectors x_u (fitted earlier)\ngiven: i7's predictions r_ui and their weights c_ui",
            ha="center", va="top", fontsize=9, color=GREY)
    # the problem and its solution
    x1 = 5.4 * cw
    arrow(ax, (x1, -M * ch / 2), (x1 + 0.9, -M * ch / 2))
    tx = x1 + 1.1
    ax.text(tx, -0.2, "find the k = 2 numbers y_i that make every x_u . y_i close to r_ui:", ha="left",
            va="center", fontsize=9.5, color=INK)
    ax.text(tx + 0.2, -0.75, "minimize   sum over u of  c_ui (r_ui - x_u . y_i)^2  +  lambda |y_i|^2", ha="left",
            va="center", fontsize=9.5, color=INK, family="monospace")
    ax.text(tx, -1.3, "a weighted ridge regression with one data point per classifier:", ha="left",
            va="center", fontsize=9.5, color=INK)
    ax.text(tx + 0.2, -1.7, "input x_u,  target r_ui,  weight c_ui;  the unknown coefficients are y_i", ha="left",
            va="center", fontsize=9, color=GREY)
    ax.text(tx, -2.25, "its solution, in closed form:", ha="left", va="center", fontsize=9.5, color=INK)
    ax.text(tx + 0.2, -2.65, "y_i = (X C_i X^T + lambda I)^-1  X C_i r_i", ha="left", va="center",
            fontsize=10.5, fontweight="bold", color=TGT_EDGE, family="monospace")
    ax.text(tx + 0.2, -3.05, "       k x k                    k x m, m x m, m", ha="left", va="center", fontsize=8.5,
            color=GREY, family="monospace")
    ax.set_xlim(-1.9, tx + 7.6)
    ax.set_ylim(-3.4, 1.3)
    save(fig, "fig5_fold_in")


# 6. The label as one more row of R -------------------------------------------------------------------
def fig_label_row():
    fig, ax = new_ax(12.5, 4.4)
    cw, ch = 0.62, 0.48
    for j in range(N):
        fill, edge = inst_colour(j)
        ax.text((j + 0.5) * cw, 0.08, f"i{j + 1}", ha="center", va="bottom", fontsize=9, color=edge)
        for u in range(M):
            ax.add_patch(Rectangle((j * cw, -(u + 1) * ch), cw, ch, facecolor=fill, edgecolor="white", lw=1.5))
            ax.text((j + 0.5) * cw, -(u + 0.5) * ch, f"{R[u, j]:.2f}", ha="center", va="center", fontsize=8.5)
        yy = -(M + 1) * ch
        known = j < N_LAB
        ax.add_patch(Rectangle((j * cw, yy), cw, ch, facecolor=LBL_FILL if known else "white",
                               edgecolor=LBL_EDGE, lw=1.2, ls="-" if known else "--"))
        ax.text((j + 0.5) * cw, yy + ch / 2, LABELS[j], ha="center", va="center", fontsize=10, color=LBL_EDGE,
                fontweight="bold")
    for u in range(M):
        ax.text(-0.1, -(u + 0.5) * ch, f"classifier {u + 1}", ha="right", va="center", fontsize=9, color=CLF_EDGE)
    ax.text(-0.1, -(M + 0.5) * ch, "label row", ha="right", va="center", fontsize=9, color=LBL_EDGE,
            fontweight="bold")
    ax.add_patch(Rectangle((0, -(M + 1) * ch), N * cw, ch, fill=False, edgecolor=LBL_EDGE, lw=2.0))
    ax.text(N * cw / 2, 0.5, "R with the labels as one more row", ha="center", va="bottom", fontsize=10.5,
            fontweight="bold", color=INK)
    ax.text(N * cw / 2, -(M + 1) * ch - 0.2,
            "known for labeled instances, missing for test instances;\n"
            "the label row gets its own vector x_label, like a classifier",
            ha="center", va="top", fontsize=9, color=GREY)
    x1 = N * cw + 0.5
    arrow(ax, (x1, -(M + 0.5) * ch), (x1 + 0.8, -(M + 0.5) * ch), colour=LBL_EDGE)
    tx = x1 + 1.0
    ax.text(tx, -0.35, "the whole objective is one matrix completion:", ha="left", va="center", fontsize=9.5)
    ax.text(tx + 0.2, -0.8, "classifier rows: fitted by squared error, weight c_ui", ha="left", va="center",
            fontsize=9, color=CLF_EDGE)
    ax.text(tx + 0.2, -1.2, "label row: fitted by cross-entropy, weight (1 - rho)", ha="left", va="center",
            fontsize=9, color=LBL_EDGE)
    ax.text(tx, -1.75, "a test label is the missing entry, read off the fit:", ha="left", va="center",
            fontsize=9.5)
    ax.text(tx + 0.2, -2.2, "P(label_i = 1) = sigmoid(x_label . y_i + b)", ha="left", va="center", fontsize=10.5,
            fontweight="bold", color=LBL_EDGE, family="monospace")
    ax.text(tx, -2.75, "there is no separate aggregator g", ha="left", va="center", fontsize=9.5, color=INK)
    ax.set_xlim(-1.9, tx + 6.2)
    ax.set_ylim(-(M + 1) * ch - 0.95, 1.0)
    save(fig, "fig6_label_row")


# 7. Train the way you test: one episode next to prediction ------------------------------------------
def fig_episode():
    fig, ax = new_ax(15.0, 4.8)
    cw, ch = 0.85, 0.5
    hidden = {1, 3}  # i2 and i4: labels hidden in this episode
    rows = ["label seen by its vector", "vector y_i comes from", "its label loss trains"]

    def panel(x0, title, roles):
        ax.text(x0 + N * cw / 2, 0.75, title, ha="center", va="bottom", fontsize=10.5, fontweight="bold",
                color=INK)
        for j, role in enumerate(roles):
            fill, edge = {"kept": (CTX_FILL, CTX_EDGE), "hidden": (HID_FILL, HID_EDGE),
                          "test": (TGT_FILL, TGT_EDGE)}[role]
            ax.add_patch(Rectangle((x0 + j * cw, -ch), cw, ch, facecolor=fill, edgecolor="white", lw=1.5))
            ax.text(x0 + (j + 0.5) * cw, -ch / 2, f"i{j + 1}", ha="center", va="center", fontsize=9, color=edge)
            vals = {"kept": ("no", "free", "read-out"), "hidden": ("no", "fold-in", "read-out\n+ X"),
                    "test": ("no", "fold-in", "")}[role]
            if title.startswith("prediction"):
                vals = ("no", "free", "read-out") if role == "kept" else ("no", "fold-in", "output")
            for r, v in enumerate(vals):
                yy = -(r + 2) * ch - 0.1
                ax.add_patch(Rectangle((x0 + j * cw, yy), cw, ch, facecolor="white", edgecolor=MUTED, lw=1.0))
                ax.text(x0 + (j + 0.5) * cw, yy + ch / 2, v, ha="center", va="center", fontsize=7.6, linespacing=0.9,
                        color=edge if v else GREY)

    roles_ep = ["hidden" if j in hidden else ("kept" if j < N_LAB else "test") for j in range(N)]
    roles_pred = ["kept" if j < N_LAB else "test" for j in range(N)]
    panel(0.0, "one training episode", roles_ep)
    x2 = N * cw + 1.4
    panel(x2, "prediction", roles_pred)
    for r, name in enumerate(rows):
        ax.text(-0.1, -(r + 2) * ch - 0.1 + ch / 2, name, ha="right", va="center", fontsize=9, color=INK)
    # legend
    ly = -5 * ch - 0.45
    for k, (lab, fill, edge) in enumerate((("labeled, label kept", CTX_FILL, CTX_EDGE),
                                           ("labeled, label hidden this episode", HID_FILL, HID_EDGE),
                                           ("test", TGT_FILL, TGT_EDGE))):
        lx = (0.0, 3.4, 8.6)[k]
        ax.add_patch(Rectangle((lx, ly - 0.3), 0.35, 0.3, facecolor=fill, edgecolor=edge, lw=1.0))
        ax.text(lx + 0.45, ly - 0.15, lab, ha="left", va="center", fontsize=9, color=edge)
    ax.text(N * cw + 0.7, -2.5 * ch, "mirrors", ha="center", va="center", fontsize=9.5, color=GREY,
            style="italic")
    ax.text((N * cw + 0.7), ly - 0.75,
            "no vector ever sees its own label. A hidden instance is treated exactly as a test instance will be: "
            "its vector\ncomes from its predictions alone, and its label loss reaches X through that fold-in. "
            "A new random subset is hidden at every step.",
            ha="center", va="top", fontsize=9, color=GREY)
    ax.set_xlim(-3.2, x2 + N * cw + 0.3)
    ax.set_ylim(ly - 1.5, 1.3)
    save(fig, "fig7_episode")


if __name__ == "__main__":
    fig_cf_matrix()
    fig_cold_start()
    fig_transpose()
    fig_masks()
    fig_fold_in()
    fig_label_row()
    fig_episode()
    print("wrote", sorted(p.name for p in OUT.glob("fig*.svg")))
