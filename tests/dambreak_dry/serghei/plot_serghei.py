#!/usr/bin/env python3
"""
plot_serghei.py — render SERGHEI dry-bed dambreak results in the HydroEXA
figure style (plot.py::render_single_frame).

One 6-panel figure per SERGHEI run (grid x time), identical in layout,
palette, scales and metrics-box styling to the HydroEXA analysis figures:

  1. 2-D water depth (SERGHEI, uniform grid — no AMR boxes to draw)
  2. grid resolution strip (uniform dx)
  3. h profiles: SERGHEI vs HydroEXA AMR (reference) vs analytical
  4. errors: full domain (symlog) + diagnostic-band zoom with L1/L2/Linf box
  5. hu profiles: SERGHEI vs HydroEXA AMR vs analytical
  6. metrics block (analyze.all_metrics + cross-code comparison)

plus one comparison figure per time: full domain + zoom on x in [4, 6] with
the slope-break (kink) locations marked — the actual question of this study.

Data sources (all produced by extract_nc.py / hydro_extract.py):
  outputs/nx<N>__t<T>/extract.npz          SERGHEI centreline + 2-D fields
  hydroexa_amr_extract.npz                 HydroEXA amr__hartenhyman
                                            composite centreline, all times

Run (anywhere numpy + matplotlib are importable; the test dir must be on
sys.path for analyze/analytical — this script inserts it):

  python3 plot_serghei.py [--nx 1024 6.0033] [--dpi 400]

Outputs land in figures/ beside this script.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

HERE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.dirname(HERE)                      # tests/dambreak_dry
sys.path.insert(0, TEST)

from analyze import (all_metrics, metrics_summary, exact_profile,
                     diagnostic_band, is_dry_bed, compare, norms)

# --- style constants: verbatim from plot.py ---------------------------------
FIGSIZE = (15, 17)
DPI = int(os.environ.get("HYDROEXA_PLOT_DPI", 400))

C_MAIN = "C0"          # HydroEXA uses C0 for its AMR curve; SERGHEI takes it
C_ANA = "black"
C_REF = "C3"           # HydroEXA AMR as the reference overlay here
REF_STYLE = dict(color=C_REF, lw=1.4, alpha=0.65)
C_CROSS = "0.4"        # SERGHEI - HydroEXA difference curve

HL, HR, X0, L = 0.005, 0.0, 5.0, 10.0
YLO, YHI = 0.0, 1.25

DEFAULT_RUNS = [(1024, 3.0043), (1024, 6.0033),
                (512, 3.0043), (512, 6.0033)]


# --- data loading -----------------------------------------------------------

def load_serghei(nx, t):
    path = os.path.join(HERE, "outputs", f"nx{nx}__t{t}", "extract.npz")
    d = np.load(path)
    return dict(nx=nx, t=float(d["t"][-1]), x=d["x"], y=d["y"],
                xc=d["xc"], hc=d["hc"], huc=d["huc"], h2d=d["h2d"][-1])


def load_hydro(t):
    """HydroEXA amr__hartenhyman composite centreline at (the plotfile at) t."""
    d = np.load(os.path.join(HERE, "hydroexa_amr_extract.npz"))
    ts, cnt = d["t"], d["cnt"]
    i = int(np.argmin(np.abs(ts - t)))
    if abs(ts[i] - t) > 1e-3:
        raise RuntimeError(f"no HydroEXA plotfile at t={t} (have {ts})")
    off = int(cnt[:i].sum())
    n = int(cnt[i])
    return dict(t=float(ts[i]), x=d["x"][off:off + n],
                h=d["h"][off:off + n], hu=d["hu"][off:off + n],
                lev=d["lev"][off:off + n])


# --- kink detector: identical to kink_check.py ------------------------------

def slope_break(x, h):
    """Max |d(dh/dx)/dx| (slope break) on a centreline profile, guarding the
    first/last 10 points. Returns (value, x_location, slope_array)."""
    sl = np.gradient(h, x)
    dsl = np.abs(np.gradient(sl, x))
    i = int(np.argmax(dsl[10:-10]) + 10)
    return float(dsl[i]), float(x[i]), sl


# --- the 6-panel HydroEXA-style figure --------------------------------------

def render_serghei_frame(serg, hydro, outname, dpi=None):
    dpi = dpi or DPI
    t = serg["t"]
    nx = serg["nx"]
    dx = serg["x"][1] - serg["x"][0]
    dh = HL - HR
    dry = is_dry_bed(HR)
    band = diagnostic_band(t, L, HL, HR, X0)
    xg, h_ana, u_ana = exact_profile(t, L, HL, HR, X0, n=2000, x_lo=0.0)

    fig = plt.figure(figsize=FIGSIZE, dpi=dpi)
    gs = gridspec.GridSpec(6, 1,
                           height_ratios=[4.0, 0.45, 3.0, 2.4, 2.6, 1.15],
                           hspace=0.45)

    # --- Panel 1: 2-D water depth -------------------------------------------
    ax1 = fig.add_subplot(gs[0])
    im = ax1.imshow(
        serg["h2d"], origin="lower",
        extent=[0.0, L, YLO, YHI],
        cmap="viridis", vmin=HR, vmax=HL,
        interpolation="nearest", aspect="equal",
    )
    ax1.text(0.985, 0.95,
             f"uniform grid {nx} x {serg['h2d'].shape[0]}, dx = {dx:.5f} m",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7,
             color="white",
             bbox=dict(boxstyle="round", facecolor="black", alpha=0.45,
                       edgecolor="none"))
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title(f"SERGHEI water depth at t = {t:.4f} s")
    cbar = fig.colorbar(im, ax=ax1, orientation="horizontal", fraction=0.07,
                        pad=0.18)
    cbar.set_label("h [m]")

    # --- Panel 2: resolution strip (uniform) ---------------------------------
    ax2 = fig.add_subplot(gs[1])
    ax2.add_patch(plt.Rectangle((0.0, 0.15), L, 0.7, facecolor=C_MAIN,
                                alpha=0.55, edgecolor="none"))
    ax2.text(0.5, 0.5, f"uniform dx = {dx:.5f} m  "
                       f"({'HydroEXA AMR level-1 cell' if nx == 1024 else 'HydroEXA level-0 cell'})",
             transform=ax2.transAxes, ha="center", va="center", fontsize=8)
    ax2.set_xlim(0.0, L)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_yticks([])
    ax2.set_xlabel("x [m]")
    ax2.set_title("Native resolution along centerline", fontsize=10, pad=3)

    # --- Panel 3: h profiles --------------------------------------------------
    ax3 = fig.add_subplot(gs[2])
    if band is not None:
        ax3.axvspan(band[0], band[1], color="0.5", alpha=0.10, zorder=0)
    ax3.plot(xg, h_ana, color=C_ANA, ls="--", lw=2.2, alpha=0.70,
             label="Analytical", zorder=5)
    if hydro is not None:
        ax3.plot(hydro["x"], hydro["h"], zorder=8,
                 label=f"HydroEXA AMR hartenhyman (t={hydro['t']:.3f})",
                 **REF_STYLE)
    ax3.plot(serg["xc"], serg["hc"], color=C_MAIN, lw=1.0, alpha=0.95,
             label=f"SERGHEI nx{nx}", zorder=10)
    ax3.set_xlim(0.0, L)
    ax3.set_ylim(HR - 0.02 * dh, HL + 0.02 * dh)
    ax3.set_ylabel("h [m]")
    ax3.set_title("Water-depth profile: SERGHEI vs HydroEXA AMR vs analytical")
    ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(True, alpha=0.25)

    # --- Panel 4: errors -------------------------------------------------------
    sub = gs[3].subgridspec(1, 2, wspace=0.16)
    ax4a = fig.add_subplot(sub[0])
    ax4b = fig.add_subplot(sub[1])

    xc, hc = serg["xc"], serg["hc"]
    e_ana = hc - np.interp(xc, xg, h_ana)
    e_cross = None
    if hydro is not None:
        e_cross = hc - np.interp(xc, hydro["x"], hydro["h"])

    ax4a.axhline(0.0, color="0.45", lw=0.8, ls=":")
    ax4a.plot(xc, e_ana, color=C_MAIN, lw=0.9, alpha=0.9,
              label="SERGHEI $-$ exact")
    if hydro is not None:
        eh = hydro["h"] - np.interp(hydro["x"], xg, h_ana)
        ax4a.plot(hydro["x"], eh, color=C_REF, lw=0.9, alpha=0.75,
                  label="HydroEXA $-$ exact")
        ax4a.plot(xc, e_cross, color=C_CROSS, lw=1.0, ls="--", alpha=0.9,
                  label="SERGHEI $-$ HydroEXA")
    if band is not None:
        ax4a.axvspan(band[0], band[1], color="0.5", alpha=0.10, zorder=0)
    ax4a.set_yscale("symlog", linthresh=1e-3 * dh)
    ax4a.set_xlim(0.0, L)
    ax4a.set_xlabel("x [m]")
    ax4a.set_ylabel(r"$\Delta h$ [m]")
    ax4a.set_title("Error across the domain (symlog)", fontsize=10)
    ax4a.legend(loc="lower right", fontsize=7)
    ax4a.grid(True, alpha=0.25, which="both")

    if band is not None:
        sel = (xc > band[0]) & (xc < band[1])
        if np.count_nonzero(sel) >= 3:
            ax4b.axhline(0.0, color="0.45", lw=0.8, ls=":")
            ax4b.plot(xc[sel], e_ana[sel], color=C_MAIN, lw=1.2, alpha=0.95,
                      label="SERGHEI $-$ exact")
            if e_cross is not None:
                ax4b.plot(xc[sel], e_cross[sel], color=C_CROSS, lw=1.2,
                          ls="--", alpha=0.9, label="SERGHEI $-$ HydroEXA")
            # L1/L2/Linf of SERGHEI - exact over the band (same box as plot.py)
            pn = norms(xc[sel], e_ana[sel])
            ax4b.text(0.02, 0.95,
                      "L1 %.2e   L2 %.2e   Linf %.2e"
                      % (pn["L1"], pn["L2"], pn["Linf"]),
                      transform=ax4b.transAxes, fontsize=8, va="top",
                      bbox=dict(boxstyle="round", facecolor="white",
                                edgecolor="0.7", alpha=0.85))
            ax4b.set_xlim(band[0], band[1])
            ax4b.set_yscale("symlog", linthresh=1e-4 * dh)
            ax4b.set_title(
                "Rarefaction fan → front (symlog)" if dry
                else "Shelf → shock elbow (symlog)", fontsize=10)
            ax4b.legend(loc="lower right", fontsize=7)
            ax4b.grid(True, alpha=0.25, which="both")
        else:
            ax4b.text(0.5, 0.5, "band too short", transform=ax4b.transAxes,
                      ha="center", va="center", fontsize=9, color="0.45")
    ax4b.set_xlabel("x [m]")
    ax4b.set_ylabel(r"$\Delta h$ [m]")
    ax4b.grid(True, alpha=0.25)

    # --- Panel 5: hu profiles ---------------------------------------------------
    ax5p = fig.add_subplot(gs[4])
    ax5p.plot(xg, h_ana * u_ana, color=C_ANA, ls="--", lw=2.2, alpha=0.70,
              label="Analytical", zorder=5)
    if hydro is not None and np.any(np.isfinite(hydro["hu"])):
        ax5p.plot(hydro["x"], hydro["hu"], label="HydroEXA AMR", zorder=8,
                  **REF_STYLE)
    ax5p.plot(serg["xc"], serg["huc"], color=C_MAIN, lw=1.0, alpha=0.95,
              label=f"SERGHEI nx{nx}", zorder=10)
    ax5p.set_xlim(0.0, L)
    ax5p.set_xlabel("x [m]")
    ax5p.set_ylabel("hu [m²/s]")
    ax5p.set_title("x-momentum profile: SERGHEI vs HydroEXA AMR vs analytical")
    ax5p.legend(loc="upper right", fontsize=8)
    ax5p.grid(True, alpha=0.25)

    # --- Panel 6: metrics -------------------------------------------------------
    ax6 = fig.add_subplot(gs[5])
    ax6.axis("off")
    m = all_metrics(xc, hc, t, L, HL, HR, X0, refs=None)
    txt = metrics_summary(m)
    if hydro is not None:
        c = compare(xc, hc, hydro["x"], hydro["h"])
        txt += (f"\nvs HydroEXA AMR:"
                f" L1 = {c['L1']:.3e}   L2 = {c['L2']:.3e}"
                f"   Linf = {c['Linf']:.3e}   [profile difference]")
    sb_s, sb_x, _ = slope_break(xc, hc)
    kink = f"kink @ x = {X0}: max slope-break {sb_s:.3e} at x = {sb_x:.4f} (SERGHEI)"
    if hydro is not None:
        sb_h, sb_xh, _ = slope_break(hydro["x"], hydro["h"])
        kink += f", {sb_h:.3e} at x = {sb_xh:.4f} (HydroEXA)"
    txt += "\n" + kink
    ax6.text(0.0, 0.55, txt, fontsize=10.5, family="monospace",
             va="center", ha="left",
             bbox=dict(boxstyle="round", facecolor="#f2f7ff",
                       edgecolor="#88aadd"))

    fig.subplots_adjust(left=0.08, right=0.90, top=0.965, bottom=0.04)
    fig.savefig(outname, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"wrote {outname}")
    return outname


# --- the focused kink-comparison figure --------------------------------------

def render_comparison(serg, hydro, t, outname, dpi=None):
    """Full domain + zoom on x in [4, 6], slope-break locations marked."""
    dpi = dpi or DPI
    xg, h_ana, _ = exact_profile(t, L, HL, HR, X0, n=4001, x_lo=0.0)
    band = diagnostic_band(t, L, HL, HR, X0)

    fig, (axf, axz) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=dpi,
                                   gridspec_kw=dict(wspace=0.18))
    for ax, (lo, hi), title in (
            (axf, (0.0, L), f"h profiles at t = {t:.4f} s — full domain"),
            (axz, (4.0, 6.0), "zoom on the sonic point x = 5")):
        if band is not None:
            ax.axvspan(band[0], band[1], color="0.5", alpha=0.10, zorder=0)
        ax.axvline(X0, color="0.3", lw=0.9, ls=":", zorder=4)
        ax.plot(xg, h_ana, color=C_ANA, ls="--", lw=2.2, alpha=0.70,
                label="Analytical (Ritter)", zorder=5)
        ax.plot(hydro["x"], hydro["h"], color=C_REF, lw=1.4, alpha=0.75,
                label="HydroEXA AMR (Harten–Hyman)", zorder=8)
        ax.plot(serg["xc"], serg["hc"], color=C_MAIN, lw=1.2, alpha=0.95,
                label=f"SERGHEI nx{serg['nx']}", zorder=10)
        # slope-break markers
        sb_s, sb_xs, _ = slope_break(serg["xc"], serg["hc"])
        sb_h, sb_xh, _ = slope_break(hydro["x"], hydro["h"])
        if lo <= sb_xs <= hi:
            ax.plot([sb_xs], [np.interp(sb_xs, serg["xc"], serg["hc"])],
                    marker="v", color=C_MAIN, ms=7, zorder=12)
        if lo <= sb_xh <= hi:
            ax.plot([sb_xh], [np.interp(sb_xh, hydro["x"], hydro["h"])],
                    marker="^", color=C_REF, ms=7, zorder=12)
        ax.set_xlim(lo, hi)
        ax.set_ylim(HR - 0.02 * (HL - HR), HL + 0.02 * (HL - HR))
        ax.set_xlabel("x [m]")
        ax.set_ylabel("h [m]")
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.25)
    axf.legend(loc="upper right", fontsize=9)
    axz.text(0.02, 0.04,
             f"slope break: SERGHEI {sb_s:.2e} @ x={sb_xs:.4f}   "
             f"HydroEXA {sb_h:.2e} @ x={sb_xh:.4f}",
             transform=axz.transAxes, fontsize=8, va="bottom",
             bbox=dict(boxstyle="round", facecolor="white",
                       edgecolor="0.7", alpha=0.85))
    fig.suptitle("x = 5 kink: SERGHEI vs HydroEXA vs Ritter "
                 "(markers = max slope-break)", fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.12)
    fig.savefig(outname, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"wrote {outname}")
    return outname


# --- main --------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--nx", type=int, default=None,
                    help="only this grid size (default: all four runs)")
    ap.add_argument("--t", type=float, default=None,
                    help="only this output time (default: both)")
    ap.add_argument("--dpi", type=int, default=None)
    ap.add_argument("--no-frames", action="store_true",
                    help="skip the 6-panel figures (comparison only)")
    args = ap.parse_args()

    figdir = os.path.join(HERE, "figures")
    os.makedirs(figdir, exist_ok=True)
    dpi = args.dpi or DPI

    runs = [(nx, t) for nx, t in DEFAULT_RUNS
            if (args.nx is None or nx == args.nx)
            and (args.t is None or abs(t - args.t) < 1e-3)]
    if not runs:
        raise SystemExit("no runs match the filters")

    print("kink detector (same as kink_check.py): max |d(dh/dx)/dx|")
    for nx, t in runs:
        serg = load_serghei(nx, t)
        hydro = load_hydro(t)
        sb_s, sb_xs, _ = slope_break(serg["xc"], serg["hc"])
        sb_h, sb_xh, _ = slope_break(hydro["x"], hydro["h"])
        print(f"  nx={nx:4d} t={t:.4f}: SERGHEI {sb_s:.3e} @ x={sb_xs:.4f}"
              f"   HydroEXA {sb_h:.3e} @ x={sb_xh:.4f}")

        if not args.no_frames:
            render_serghei_frame(
                serg, hydro,
                os.path.join(figdir, f"serghei_nx{nx}_t{t:.4f}.png"),
                dpi=dpi)
        render_comparison(
            serg, hydro, t,
            os.path.join(figdir, f"comparison_nx{nx}_t{t:.4f}.png"),
            dpi=dpi)


if __name__ == "__main__":
    main()