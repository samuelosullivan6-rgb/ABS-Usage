"""Figures for the ACC write-up (docs/figures/acc_*.png).
Usage: python scripts/17_acc_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from abs_judgment.config import PROCESSED, ROOT  # noqa: E402

FIG = ROOT / "docs" / "figures"
INK, MUTED, GRID, S1, S2 = "#15202e", "#6b7686", "#e6eaf0", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10.5, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})


def missed_calls() -> None:
    """2026 tournament: every call ABS would reverse, drawn on one box scaled to each hitter's zone."""
    pt = pd.read_parquet(PROCESSED / "acc_pitches.parquet")
    d = pt[(pt.season == 2026) & pt.tournament & pt.miss].copy()
    n_games = pt[(pt.season == 2026) & pt.tournament].game_pk.nunique()
    # inches beyond the box vertically, on a box of the median hitter's size
    top, bot = d.sz_top.median() * 12, d.sz_bot.median() * 12
    z = d.mid_z * 12
    lo, hi = d.sz_bot * 12, d.sz_top * 12
    d["z"] = np.where(z > hi, top + z - hi, np.where(z < lo, bot - (lo - z), bot + (z - lo) / (hi - lo) * (top - bot)))
    d["x"] = d.mid_x * 12
    fig, ax = plt.subplots(figsize=(6.4, 6.6), dpi=170)
    fig.patch.set_facecolor("white")
    ax.add_patch(Rectangle((-8.5, bot), 17, top - bot, fill=False, ec=INK, lw=1.6, zorder=2))
    for col, color, mk, lab in (("wrong_strike", S2, "o", "Called strike, off the box"), ("wrong_ball", S1, "D", "Called ball, touched the box")):
        q = d[d[col]]
        ax.scatter(q.x, q.z, s=34 if mk == "o" else 28, marker=mk, color=color, edgecolor="white", linewidth=0.8, zorder=3, label=f"{lab} ({len(q)})")
    ax.set_aspect("equal"); ax.set_xlim(-16, 16); ax.set_ylim(bot - 7, top + 7)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=False, fontsize=9.5, handletextpad=0.3)
    ax.set_title(f"{len(d)} calls ABS would have reversed, 2026 ACC tournament", loc="left", fontsize=12, color=INK, pad=22)
    ax.text(0, 1.015, f"{n_games} games. Umpire's view, ball centers. A ball touching the box is a strike, so some centers sit just outside it.",
            transform=ax.transAxes, color=MUTED, fontsize=7.6, va="bottom")
    fig.tight_layout(); fig.savefig(FIG / "acc_missed_calls_2026.png"); plt.close(fig)


def called_zone() -> None:
    """Called-strike share in the first inch outside the box, ACC against MLB, by side."""
    z = pd.read_csv(PROCESSED / "acc_ump_zone.csv")
    z = z[z.band == "0-1 in outside"]
    order = [("above", "Above the box"), ("side", "Off the side"), ("below", "Below the box")]
    fig, ax = plt.subplots(figsize=(7.4, 3.9), dpi=170)
    fig.patch.set_facecolor("white")
    h = 0.34
    for j, (name, lab, color) in enumerate((("ACC 2022-26", "ACC, 2022 to 2026", S2), ("MLB 2026", "MLB, 2026", S1))):
        d = z[z["sample"] == name].set_index("direction")
        y = np.arange(3) + (j - 0.5) * (h + 0.04)
        v = np.array([d.loc[k, "called_strike_share"] for k, _ in order]) * 100
        e = np.array([d.loc[k, "se"] for k, _ in order]) * 100
        ax.barh(y, v, height=h, color=color, label=lab, zorder=3)
        ax.errorbar(v, y, xerr=e, fmt="none", ecolor=INK, elinewidth=1, zorder=4)
        for yy, vv, ee, (k, _) in zip(y, v, e, order):
            ax.text(vv + ee + 1, yy, f"{vv:.0f}%  (n={int(d.loc[k, 'takes']):,})", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(3)); ax.set_yticklabels([n for _, n in order], color=INK); ax.invert_yaxis()
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 25)); ax.set_xticklabels([f"{v}%" for v in range(0, 101, 25)])
    ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_title("How often a pitch just off the ABS box is called a strike", loc="left", fontsize=12, color=INK, pad=22)
    ax.text(0, 1.03, "Takes whose edge missed the box by an inch or less. Bars are one standard error.", transform=ax.transAxes, color=MUTED, fontsize=9, va="bottom")
    fig.tight_layout(); fig.savefig(FIG / "acc_called_zone.png"); plt.close(fig)


if __name__ == "__main__":
    missed_calls(); called_zone(); print("wrote", FIG / "acc_missed_calls_2026.png", "and", FIG / "acc_called_zone.png")
