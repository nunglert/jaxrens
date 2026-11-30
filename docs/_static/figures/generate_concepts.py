"""Generate the core-concepts figures used by the docs subpages.

Run from the repo root:
    python docs/_static/figures/generate_concepts.py

Each figure is generated from analytical / synthetic data so the script has
no dependency on live NS runs.  Committed PNGs live alongside this script.
Regenerate whenever the conceptual explanation changes.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from _common import FIGDIR


def fig_ns_prior_mass() -> None:
    """Prior-mass contraction and E_max trace, NS-loop page."""
    n_live = 128
    n_iter = 1600
    i = np.arange(n_iter)
    log_X = -i / n_live

    emin, emax0 = -6.0, 1.5
    emax = emax0 + (emin - emax0) * (1 - np.exp(-i / 250))
    emax += 0.08 * np.sin(i * 0.015) * np.exp(-i / 400)

    fig, ax1 = plt.subplots()
    color1 = "#1f77b4"
    ax1.plot(i, log_X, color=color1, lw=1.8, label=r"$\log X_i$")
    ax1.set_xlabel("NS iteration $i$")
    ax1.set_ylabel(r"$\log X_i$  (prior mass)", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = "#d62728"
    ax2.plot(i, emax, color=color2, lw=1.5, label=r"$E_\mathrm{max}(i)$")
    ax2.set_ylabel(r"$E_\mathrm{max}(i)$  (arb.)", color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.grid(False)

    ax1.set_title("Prior-mass contraction & Emax descent (synthetic)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "ns_prior_mass.png")
    plt.close(fig)


def fig_mwg_acceptance() -> None:
    """Per-move acceptance trace, MWG page (synthetic trace)."""
    rng = np.random.default_rng(0)
    n_iter = 600
    i = np.arange(n_iter)

    def noisy_line(
        target_start: float, target_end: float, tau: float
    ) -> np.ndarray:
        baseline = target_end + (target_start - target_end) * np.exp(-i / tau)
        return np.clip(baseline + 0.06 * rng.standard_normal(n_iter), 0.0, 1.0)

    series = {
        "galilean": noisy_line(0.9, 0.45, 200),
        "volume": noisy_line(0.8, 0.40, 150),
        "shear": noisy_line(0.7, 0.35, 180),
        "stretch": noisy_line(0.7, 0.35, 180),
    }

    fig, ax = plt.subplots()
    for name, y in series.items():
        ax.plot(i, y, lw=1.4, label=name)
    ax.axhspan(0.3, 0.5, color="tab:green", alpha=0.08, lw=0)
    ax.set_xlabel("NS iteration")
    ax.set_ylabel("acceptance rate")
    ax.set_ylim(0, 1)
    ax.set_title("Per-move acceptance under adaptation (synthetic)")
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGDIR / "mwg_acceptance.png")
    plt.close(fig)


def fig_ensemble_tilt() -> None:
    """H(V) for NVT, NPT, muVT (schematic), backends/ensembles page."""
    V = np.linspace(6.0, 60.0, 400)
    U = 3.0 / V**2 - 2.0 / V + 0.5
    U -= U.min()

    P_npt = 0.05
    mu = 0.8
    N_of_V = 1.0 + 0.01 * V

    H_nvt = U
    H_npt = U + P_npt * V
    H_muvt = U + P_npt * V - mu * N_of_V

    fig, ax = plt.subplots()
    ax.plot(V, H_nvt, lw=1.8, label=r"$H_\mathrm{NVT} = U$")
    ax.plot(V, H_npt, lw=1.8, label=r"$H_\mathrm{NPT} = U + PV$")
    ax.plot(V, H_muvt, lw=1.8, label=r"$H_{\mu VT} = U + PV - \mu N$")
    ax.set_xlabel(r"cell volume $V$")
    ax.set_ylabel(r"effective energy $H$")
    ax.set_title("Ensemble correction tilts the integrand (schematic)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGDIR / "ensemble_tilt.png")
    plt.close(fig)


def fig_rens_acceptance() -> None:
    """Synthetic RENS pairwise acceptance vs log pressure ratio."""
    log_ratio = np.linspace(0.0, 3.5, 64)
    alpha = np.exp(-0.65 * log_ratio)
    alpha += 0.02 * np.random.default_rng(1).standard_normal(log_ratio.size)
    alpha = np.clip(alpha, 0.0, 1.0)

    fig, ax = plt.subplots()
    ax.plot(log_ratio, alpha, "o-", lw=1.4, ms=4)
    ax.set_xlabel(r"$\log(P_j / P_i)$  (adjacent-pair pressure ratio)")
    ax.set_ylabel(r"RENS swap acceptance $\alpha_{ij}$")
    ax.set_ylim(0, 1)
    ax.set_title("Pressure-RENS acceptance falls off with pressure spacing")
    fig.tight_layout()
    fig.savefig(FIGDIR / "rens_acceptance.png")
    plt.close(fig)


def fig_pytree_shapes() -> None:
    """Shape table for SingleRun / VmapRuns / PmapVmapRuns."""
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.grid(False)

    header = ["", "positions", "energy", "log_evidence"]
    rows = [
        ("SingleRun", "(K, N, 3)", "(K,)", "()"),
        ("VmapRuns", "(R, K, N, 3)", "(R, K)", "(R,)"),
        ("PmapVmapRuns", "(G, P, K, N, 3)", "(G, P, K)", "(G, P)"),
    ]

    col_x = [0.4, 2.5, 5.4, 7.6]
    header_y = 4.1
    row_ys = [3.1, 2.2, 1.3]
    cell_colors = {
        "SingleRun": "#e7f1fb",
        "VmapRuns": "#fff3e0",
        "PmapVmapRuns": "#e9f5e9",
    }

    for x, text in zip(col_x, header):
        ax.text(
            x,
            header_y,
            text,
            fontsize=10,
            fontweight="bold",
            family="monospace",
        )

    for row, y in zip(rows, row_ys):
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (col_x[0] - 0.2, y - 0.35),
                col_x[-1] + 2.0 - col_x[0] + 0.2,
                0.7,
                boxstyle="round,pad=0.05",
                linewidth=0.8,
                facecolor=cell_colors[row[0]],
                edgecolor="#666",
            )
        )
        for x, cell in zip(col_x, row):
            ax.text(x, y, cell, fontsize=10, family="monospace", va="center")

    ax.set_title(
        "Batch-axis shapes for the three BatchDescriptor backends",
        fontsize=11,
        pad=6,
    )
    fig.tight_layout()
    fig.savefig(FIGDIR / "pytree_shapes.png")
    plt.close(fig)


def fig_surface_cell() -> None:
    """Side view of a slab-run cell, surfaces page.

    Drawn to scale for LJ(111) in reduced units (nearest-neighbour distance
    2^(1/6) sigma, five layers, 4 sigma region and cutoff), but with a wider
    slab than the 4 x 4 cell so the picture reads.  Saved as SVG on a white
    background, so it stays legible under the dark theme.
    """
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    nn = 2 ** (1 / 6)
    d = nn * np.sqrt(2 / 3)  # (111) layer spacing
    n_layers, n_row = 5, 8
    width = n_row * nn
    top = (n_layers - 1) * d
    z_lo, z_hi = top, top + 4.0
    bottom = -0.6  # cell bottom, a little below the first layer
    z_img = z_hi + 4.0 + 0.25  # first layer of the periodic image
    cell_top = z_img + bottom
    r_atom = 0.42 * nn

    slab_fc, slab_ec = "#b8c0ca", "#56606c"
    mob_fc, mob_ec = "#f28e2b", "#a4561a"
    region_c, wall_c, ink, grey = "#4e79a7", "#c0392b", "#2b2b2b", "#7a828c"

    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_aspect("equal")
    ax.axis("off")

    cell = Rectangle(
        (0, bottom),
        width,
        cell_top - bottom,
        fill=False,
        ec=ink,
        lw=1.6,
        zorder=6,
    )
    ax.add_patch(cell)
    image_clip = Rectangle((0, cell_top), width, 3 * d, transform=ax.transData)

    def atom(x, z, fc, ec, alpha=1.0, clip=cell):
        c = Circle((x, z), r_atom, fc=fc, ec=ec, lw=1.0, alpha=alpha, zorder=3)
        ax.add_patch(c)
        c.set_clip_path(clip)

    def layer_x(k):
        # ABC stacking seen from the side: rows shift by nn/3 per layer;
        # one extra atom on each side so the clipped edges look periodic
        return [(i + (k % 3) / 3.0) * nn for i in range(-1, n_row + 1)]

    # Region bands
    ax.add_patch(
        Rectangle(
            (0, bottom),
            width,
            z_lo - bottom,
            fc="#eef0f3",
            ec="none",
            zorder=0,
        )
    )
    ax.add_patch(
        Rectangle(
            (0, z_lo), width, z_hi - z_lo, fc="#e7f0fa", ec="none", zorder=0
        )
    )
    ax.add_patch(
        Rectangle(
            (0, z_hi),
            width,
            cell_top - z_hi,
            fc="white",
            ec="#d5d9de",
            hatch="////",
            lw=0,
            zorder=0,
        )
    )

    # Fixed slab, and the periodic image of its bottom above the cell
    for k in range(n_layers):
        for x in layer_x(k):
            atom(x, k * d, slab_fc, slab_ec)
    for k in range(2):
        for x in layer_x(k):
            atom(
                x, z_img + k * d, slab_fc, slab_ec, alpha=0.35, clip=image_clip
            )

    # Mobile atoms: adatoms in hollow sites of the next layer, one in the gas
    hollow = layer_x(n_layers)
    for i in (2, 3, 6):
        atom(hollow[i], top + d, mob_fc, mob_ec)
    atom(3.6 * nn, z_lo + 2.4, mob_fc, mob_ec)

    # A GMC trajectory reflecting off the wall
    p0 = np.array([5.9 * nn, z_lo + 2.25])
    p1 = np.array([6.8 * nn, z_hi])
    p2 = np.array([7.5 * nn, z_lo + 2.5])
    atom(*p0, mob_fc, mob_ec)
    for a, b, shrink in ((p0, p1, 12), (p1, p2, 0)):
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                arrowstyle="-|>",
                mutation_scale=10,
                lw=1.2,
                color=mob_ec,
                linestyle=(0, (3, 2)),
                zorder=4,
                shrinkA=shrink,
                shrinkB=0,
            )
        )

    # Wall
    ax.plot(
        [0, width],
        [z_hi, z_hi],
        color=wall_c,
        lw=2.2,
        ls=(0, (6, 3)),
        zorder=7,
    )
    ax.text(
        0.25,
        z_hi + 0.22,
        "reflective wall",
        color=wall_c,
        fontsize=10,
        va="bottom",
        zorder=8,
        bbox=dict(fc="white", ec="none", pad=1.0),
    )
    ax.text(
        0.25,
        z_hi - 0.3,
        "mobile atoms = walker state",
        color=region_c,
        fontsize=9,
        va="top",
        zorder=8,
    )
    ax.text(
        width / 2,
        z_img + d + 0.75,
        "periodic image of the slab",
        color=grey,
        fontsize=9,
        ha="center",
    )

    # Height ticks on the left
    for z, lab in ((z_lo, r"$z_\mathrm{lo}$"), (z_hi, r"$z_\mathrm{hi}$")):
        ax.plot([-0.25, 0], [z, z], color=ink, lw=1.2)
        ax.text(-0.35, z, lab, ha="right", va="center", fontsize=12)

    # Regions and their extents on the right
    def dim(x, z0, z1, title, sub, color=ink):
        ax.add_patch(
            FancyArrowPatch(
                (x, z0 + 0.05),
                (x, z1 - 0.05),
                arrowstyle="<|-|>",
                mutation_scale=9,
                lw=1.1,
                color=color,
            )
        )
        zc = (z0 + z1) / 2
        ax.text(
            x + 0.3,
            zc + 0.18,
            title,
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=color,
        )
        ax.text(
            x + 0.3,
            zc - 0.05,
            sub,
            va="top",
            fontsize=9.5,
            color=color,
            linespacing=1.4,
        )

    xd = width + 0.5
    dim(xd, z_hi, cell_top, "Region 3", "vacuum\n" + r"$\geq$ cutoff")
    dim(
        xd,
        z_lo,
        z_hi,
        "Region 2",
        "sampling region\nregion_height",
        color=region_c,
    )
    dim(xd, bottom, z_lo, "Region 1", "fixed slab\nsurface.slab_file")

    # Cell period and surface normal on the left
    xh = -1.7
    ax.add_patch(
        FancyArrowPatch(
            (xh, bottom),
            (xh, cell_top),
            arrowstyle="<|-|>",
            mutation_scale=9,
            lw=1.1,
            color=grey,
        )
    )
    ax.text(
        xh - 0.2,
        (bottom + cell_top) / 2,
        r"cell period  $h = \mathbf{c}\cdot\hat{n}$",
        rotation=90,
        ha="right",
        va="center",
        fontsize=10,
        color=grey,
    )
    ax.add_patch(
        FancyArrowPatch(
            (-0.9, bottom),
            (-0.9, bottom + 1.6),
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.5,
            color=ink,
        )
    )
    ax.text(-0.75, bottom + 1.0, r"$\hat{n}$", fontsize=13, va="center")

    ax.set_xlim(-2.6, width + 3.3)
    ax.set_ylim(bottom - 0.4, z_img + 2 * d + 1.2)
    fig.savefig(FIGDIR / "surface_cell.svg", facecolor="white")
    plt.close(fig)


def fig_surface_moves() -> None:
    """The three single-atom jump moves of slab runs, surfaces page.

    Same side view and colours as ``fig_surface_cell``: ABC-stacked (111)
    layers, so moving up one layer shifts a site by nn/3 in projection.
    The moved atom's old position is drawn as a dashed ghost.
    """
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    nn = 2 ** (1 / 6)
    d = nn * np.sqrt(2 / 3)
    n_row = 7
    width = n_row * nn
    top = 1 * d  # two slab layers shown, at 0 and d
    z_lo, z_hi = top, top + 4.0
    r_atom = 0.42 * nn

    slab_fc, slab_ec = "#b8c0ca", "#56606c"
    mob_fc, mob_ec = "#f28e2b", "#a4561a"
    region_c, wall_c, ink = "#4e79a7", "#c0392b", "#2b2b2b"

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6))
    fig.patch.set_facecolor("white")

    def site_x(k, i):
        return (i + (k % 3) / 3.0) * nn

    def panel(ax, title, formula):
        ax.set_facecolor("white")
        ax.set_aspect("equal")
        ax.axis("off")
        frame = Rectangle((0, -0.9), width, z_hi + 0.9, fill=False, ec="none")
        ax.add_patch(frame)
        ax.add_patch(
            Rectangle(
                (0, -0.9), width, z_lo + 0.9, fc="#eef0f3", ec="none", zorder=0
            )
        )
        ax.add_patch(
            Rectangle(
                (0, z_lo),
                width,
                z_hi - z_lo,
                fc="#e7f0fa",
                ec="none",
                zorder=0,
            )
        )
        ax.plot(
            [0, width],
            [z_hi, z_hi],
            color=wall_c,
            lw=2.0,
            ls=(0, (6, 3)),
            zorder=5,
        )
        for k in range(2):
            for i in range(-1, n_row + 1):
                atom(ax, site_x(k, i), k * d, frame)
        ax.set_title(
            title,
            fontsize=12,
            fontweight="bold",
            color=ink,
            fontfamily="monospace",
            pad=6,
        )
        ax.text(
            width / 2,
            -1.35,
            formula,
            ha="center",
            va="top",
            fontsize=11,
            color=ink,
        )
        ax.set_xlim(-0.2, width + 0.2)
        ax.set_ylim(-2.4, z_hi + 0.4)
        return frame

    def atom(ax, x, z, clip, fc=slab_fc, ec=slab_ec, ghost=False):
        if ghost:
            c = Circle(
                (x, z),
                r_atom,
                fc="none",
                ec=mob_ec,
                lw=1.2,
                ls=(0, (2.5, 2)),
                zorder=3,
            )
        else:
            c = Circle((x, z), r_atom, fc=fc, ec=ec, lw=1.0, zorder=3)
        ax.add_patch(c)
        c.set_clip_path(clip)

    def mobile(ax, x, z, clip):
        atom(ax, x, z, clip, fc=mob_fc, ec=mob_ec)

    def jump(ax, a, b, rad):
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>",
                mutation_scale=13,
                lw=1.6,
                color=mob_ec,
                zorder=6,
                shrinkA=14,
                shrinkB=14,
            )
        )

    k_ad = 2  # adlayer = next layer above the slab
    z_ad = 2 * d

    # reinsert: a stranded gas atom jumps to a uniform point of the region
    ax = axes[0]
    clip = panel(ax, "reinsert", "uniform point of the region")
    for i in (1, 2):
        mobile(ax, site_x(k_ad, i), z_ad, clip)
    old = (5.4 * nn, z_hi - 0.8)
    new = (site_x(k_ad, 4), z_ad)
    atom(ax, *old, clip, ghost=True)
    mobile(ax, *new, clip)
    jump(ax, old, new, 0.3)
    ax.text(
        old[0] - 0.6,
        old[1],
        "stranded\nin the gas",
        ha="right",
        va="center",
        fontsize=9,
        color=region_c,
    )

    # lattice_site: an adatom hops by lattice vectors, same site type
    ax = axes[1]
    clip = panel(ax, "lattice_site", r"$i\,\mathbf{a}_s + j\,\mathbf{b}_s$")
    for i in (0, 1):
        mobile(ax, site_x(k_ad, i), z_ad, clip)
    old = (site_x(k_ad, 2), z_ad)
    new = (site_x(k_ad, 5), z_ad)
    atom(ax, *old, clip, ghost=True)
    mobile(ax, *new, clip)
    jump(ax, old, new, -0.55)
    ax.text(
        (old[0] + new[0]) / 2,
        z_ad + 1.35,
        r"$3\,\mathbf{a}_s$",
        ha="center",
        fontsize=11,
        color=mob_ec,
    )

    # layer_hop: an atom on top of the adlayer drops into a vacancy below
    ax = axes[2]
    clip = panel(
        ax,
        "layer_hop",
        r"$\pm(\mathbf{o} + d\,\hat{n}) + i\,\mathbf{a}_s + j\,\mathbf{b}_s$",
    )
    vacancy = 4
    for i in range(-1, n_row + 1):
        if i != vacancy:
            mobile(ax, site_x(k_ad, i), z_ad, clip)
    old = (site_x(k_ad + 1, 2), z_ad + d)
    new = (site_x(k_ad, vacancy), z_ad)
    atom(ax, *old, clip, ghost=True)
    mobile(ax, *new, clip)
    jump(ax, old, new, -0.5)
    ax.text(
        old[0],
        z_ad + d + 0.75,
        "adatom",
        ha="center",
        fontsize=9,
        color=region_c,
    )
    ax.text(
        new[0] + 0.15,
        z_ad + 1.5,
        "vacancy",
        ha="left",
        fontsize=9,
        color=region_c,
    )

    fig.subplots_adjust(wspace=0.08)
    fig.savefig(FIGDIR / "surface_moves.svg", facecolor="white")
    plt.close(fig)


def main() -> None:
    fig_ns_prior_mass()
    fig_mwg_acceptance()
    fig_ensemble_tilt()
    fig_rens_acceptance()
    fig_pytree_shapes()
    fig_surface_cell()
    fig_surface_moves()


if __name__ == "__main__":
    main()
    print(f"wrote core-concepts figures to {FIGDIR}")
