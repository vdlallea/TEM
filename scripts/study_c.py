import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from src.geometry import UM
from src.geometry import make_layered_mesh, make_mesh
from src.solver import assemble_inductance_matrix, solve_rl, SIGMA_CU
from src.physics import r_dc, skin_depth



W, T, H = 4.0, 2.0, 3.0      # µm, zelfde als deel (b)
NX, NY, NL = 24, 16, 3       # mesh koper + cellen in de laag
SIGMA_B = 5e5                # S/m, TaN (orde van grootte, bron vermelden!)
F_DC = 1e3                   # Hz, "DC": skindiepte ≫ afmetingen

def solve_layered(d_um, freqs, sigma_b=SIGMA_B, bottom=True, top=False, sides=False, nx=NX, ny=NY, nl=NL):
    mesh, mask = make_layered_mesh(W, T, H, d_um, nx=nx, ny=ny, nl=nl,
                                   bottom=bottom, top=top, sides=sides)
    sigma = np.where(mask, sigma_b, SIGMA_CU)
    Lbar = assemble_inductance_matrix(mesh)
    res = solve_rl(mesh, Lbar, freqs, sigma=sigma)
    return res, mesh, mask
def solve_reference(freqs):
    """Strip zonder laag, op hetzelfde rooster als deel (b)."""
    mesh = make_mesh(W, T, H, nx=NX, ny=NY)
    res = solve_rl(mesh, assemble_inductance_matrix(mesh), freqs, sigma=SIGMA_CU)
    return res, mesh, np.zeros(mesh.n_cells, dtype=bool)

def check_fallback(d_um=0.3): 
    """ Doet een validatie van de make_layered_mesh en van de solve_layered functies. 
    Dit wordt gedaan door de rand van koper te kiezen. 
    Hetzelfde resultaat wordt verkregen als een simulatie zonder rand. """
    
    res, mesh, mask = solve_layered(d_um, [F_DC], sigma_b=SIGMA_CU,
                                    bottom=True, top=True, sides=True)
    R_ref = r_dc(W, T)
    print(f"Terugval: R = {res.R[0]:.2f}, R_dc = {R_ref:.2f}, "
          f"fout = {abs(res.R[0] - R_ref) / R_ref:.2e}")

def check_dc_parallel(d_um=0.3):
    """Vergelijkt de gesimuleerde weerstand bij 1 kHz met koper en laag in parallel
    (damascene: laag onderaan en aan de zijkanten)."""
    res, mesh, mask = solve_layered(d_um, [F_DC], bottom=True, sides=True)
    A_b  = np.sum(mesh.alpha[mask])    # oppervlakte van de laag
    A_cu = np.sum(mesh.alpha[~mask])   # oppervlakte van het koper
    R_ana = 1/(SIGMA_CU*A_cu + SIGMA_B*A_b)  # 1 / (σ_Cu·A_Cu + σ_B·A_B)

    print(f"dc_parallel: R = {res.R[0]:.2f}, R_ana = {R_ana:.2f}, "
          f"fout = {abs(res.R[0] - R_ana) / R_ana:.2e}")

    A_cu_exact = (W - 2*d_um) * (T - d_um) * 1e-12   # µm² → m²
    print(f"A_cu mesh = {A_cu:.4e}, exact = {A_cu_exact:.4e}")

def zs_layered(f, d_um, sigma_b=SIGMA_B):
    """Oppervlakte-impedantie van een vlakke laag (dikte d, sigma_b) op half-oneindig koper."""
    d = d_um * 1e-6                                   # µm -> m
    delta_cu = skin_depth(f, SIGMA_CU)
    delta_b = skin_depth(f, sigma_b)
    Z_cu = (1 + 1j) / (SIGMA_CU * delta_cu)
    Z_b = (1 + 1j) / (sigma_b * delta_b)
    th = np.tanh((1 + 1j) * d / delta_b)              # tanh(k_b d)
    return Z_b * (Z_cu + Z_b * th) / (Z_b + Z_cu * th)

def check_hf(d_list=(0.02, 0.1, 0.3), f=1e11):
    Z_cu = (1 + 1j) / (SIGMA_CU * skin_depth(f, SIGMA_CU))
    for d in d_list:
        ratio_ana = zs_layered(f, d).real / Z_cu.real
        res, *_ = solve_layered(d, [f], bottom=True)
        res0, *_ = solve_reference([f])
        ratio_sim = res.R[0] / res0.R[0]
        print(f"d = {d:5.2f} µm | sim: {ratio_sim:.4f} | formule: {ratio_ana:.4f}")
import time   # bovenaan bij de andere imports


def check_convergence(d_um=0.3, f=1e11):
    """Convergentie van R en L voor het zwaarste geval (damascene, hoogste frequentie).

    Test 1: laag verfijnen (nl) bij vaste kopermesh.
    Test 2: koper verfijnen (nx, ny) bij vaste nl.
    Referentie = fijnste mesh; fout = relatief verschil t.o.v. die referentie.
    """
    cases = [
        # (nl, nx, ny)
        (2, 24, 16),
        (3, 24, 16),   # gekozen mesh
        (5, 24, 16),
        (3, 32, 20),
        (3, 40, 26),
        (5, 40, 26),   # referentie (fijnste)
    ]

    rows = []
    for nl, nx, ny in cases:
        t0 = time.perf_counter()
        res, mesh, _ = solve_layered(d_um, [f], bottom=True, sides=True,
                                     nx=nx, ny=ny, nl=nl)
        dt = time.perf_counter() - t0
        rows.append((nl, nx, ny, mesh.n_cells, res.R[0], res.L[0], dt))

    R_ref, L_ref = rows[-1][4], rows[-1][5]

    print(f"\nConvergentie: damascene, d = {d_um} µm, f = {f:.0e} Hz")
    print(f"{'nl':>3} {'koper':>7} {'N':>5} {'R [Ohm/m]':>11} {'L [nH/m]':>9} "
          f"{'fout R':>8} {'fout L':>8} {'tijd [s]':>9}")
    for nl, nx, ny, N, R, L, dt in rows:
        eR = abs(R - R_ref) / R_ref
        eL = abs(L - L_ref) / L_ref
        print(f"{nl:>3} {f'{nx}x{ny}':>7} {N:>5} {R:>11.1f} {L*1e9:>9.2f} "
              f"{eR:>8.2%} {eL:>8.2%} {dt:>9.2f}")

# ===================== FIGUREN DEEL (c) =====================

# Configuraties van de barrièrelaag: naam -> (bottom, top, sides)
CONFIGS = {
    "zonder laag": None,
    "onder": (True, False, False),
    "boven": (False, True, False),
    "damascene (onder + zijkanten)": (True, False, True)
}
D_REF = 0.3                     # µm, laagdikte voor fig_configs en fig_current
F_J = 1e11                      # Hz, frequentie voor de stroomkaarten


def _solve_config(cfg, d_um, freqs):
    """Los één configuratie op. 'zonder laag' = homogene koperstrip op het rooster van deel (b)."""
    if cfg is None:
        return solve_reference(freqs)
    bottom, top, sides = cfg
    return solve_layered(d_um, freqs, bottom=bottom, top=top, sides=sides)


def fig_configs(d_um=D_REF, n_freq=16, path="results/c_configs.png"):
    """R(f)/R_DC, extra weerstand t.o.v. zonder laag (%) en L(f) voor elke configuratie."""
    freqs = np.logspace(6, 11, n_freq)
    R_dc0 = r_dc(W, T)                                  # homogene koperstrip, referentie
    out = {name: _solve_config(cfg, d_um, freqs)[0] for name, cfg in CONFIGS.items()}
    R0 = out["zonder laag"].R

    print(f"\n=== Configuraties, d = {d_um} µm ===")
    print(f"{'configuratie':>30} | {'R_DC/R_DC0':>10} | {'dR @1MHz':>9} {'dR @100GHz':>11} | {'L @100GHz [nH/m]':>16}")
    for name, res in out.items():
        dR = (res.R / R0 - 1) * 100
        print(f"{name:>30} | {res.R[0] / R_dc0:10.3f} | {dR[0]:8.1f}% {dR[-1]:10.1f}% | {res.L[-1] * 1e9:16.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for name, res in out.items():
        style = "k--" if name == "zonder laag" else "-"
        axes[0].semilogx(freqs, (res.R / R0 - 1) * 100, style, marker="o", ms=3, label=name)
        axes[1].semilogx(freqs, res.L * 1e9, style, marker="o", ms=3, label=name)
    axes[0].set_ylabel(r"$R / R_{\mathrm{zonder\ laag}} - 1$  [%]")
    axes[1].set_ylabel(r"$L$ [nH/m]")
    for ax in axes:
        ax.set_xlabel("f [Hz]")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Barrièrelaag: d = {d_um} µm, σ_B = {SIGMA_B:.0e} S/m  (w = {W}, t = {T}, h = {H} µm)")
    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.show()
    return out


def fig_current(d_um=D_REF, f=F_J, path="results/c_current.png"):
    """|J_z|/J_DC bij frequentie f voor elke configuratie; stippellijn = grens koper/laag."""
    J_dc = 1.0 / (W * UM * T * UM)                     # uniforme stroom over de volledige doorsnede
    lim = 30.0                                          # zelfde log-schaal als in deel (b)
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(16, 3.4), constrained_layout=True)

    print(f"\n=== Stroomdichtheid bij {f / 1e9:g} GHz, d = {d_um} µm ===")
    print(f"{'configuratie':>30} | {'stroom in laag':>14} | {'max |J|/J_DC':>12}")
    for ax, (name, cfg) in zip(axes, CONFIGS.items()):
        res, mesh, mask = _solve_config(cfg, d_um, [f])
        J = res.J[0]
        Jn = np.abs(J) / J_dc
        frac = 0.0 if cfg is None else abs(np.sum(J[mask] * mesh.alpha[mask]))   # I_tot = 1 A
        print(f"{name:>30} | {frac:13.2%} | {Jn.max():12.2f}")

        pcm = ax.pcolormesh(mesh.xe / UM, (mesh.ye - H * UM) / UM,
                            Jn.reshape(mesh.nx, mesh.ny).T, shading="flat",
                            cmap="coolwarm", norm=LogNorm(vmin=1 / lim, vmax=lim))
        if cfg is not None:                            # omtrek van het koper tekenen
            bottom, top, sides = cfg
            x0 = -W / 2 + (d_um if sides else 0)
            y0 = d_um if bottom else 0
            wc = W - (2 * d_um if sides else 0)
            tc = T - d_um * (int(bottom) + int(top))
            ax.add_patch(Rectangle((x0, y0), wc, tc, fill=False, ls="--", lw=0.8, ec="k"))
        ax.set_aspect("equal")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("x [µm]")
        ax.set_ylabel("y − h [µm]")
    cbar = fig.colorbar(pcm, ax=axes.tolist(), label=r"$|J_z| / J_{DC}$")
    cbar.set_ticks([0.03, 0.1, 0.3, 1, 3, 10, 30])
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    cbar.ax.minorticks_off()
    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.show()


def fig_thickness(d_list=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3), freqs=(F_DC, 1e10, 1e11),
                  path="results/c_thickness.png"):
    """Extra weerstand (%) door een damascene-barrière in functie van de dikte d,
    t.o.v. de homogene koperstrip op het rooster van deel (b)."""
    freqs = list(freqs)
    dR = np.empty((len(d_list), len(freqs)))
    for i, d in enumerate(d_list):
        res, *_ = solve_layered(d, freqs, bottom=True, sides=True)
        res0, *_ = solve_reference(freqs)
        dR[i] = (res.R / res0.R - 1) * 100

    labels = ["DC" if f < 1e6 else f"{f / 1e9:g} GHz" for f in freqs]
    print("\n=== Extra weerstand door damascene-barrière [%] ===")
    print(f"{'d [nm]':>7} | " + " ".join(f"{l:>9}" for l in labels))
    for d, row in zip(d_list, dR):
        print(f"{d * 1e3:7.0f} | " + " ".join(f"{v:9.2f}" for v in row))

    fig, ax = plt.subplots(figsize=(5.5, 4), constrained_layout=True)
    for j, lab in enumerate(labels):
        ax.loglog(np.array(d_list) * 1e3, dR[:, j], marker="o", label=lab)
    ax.set_xlabel("laagdikte d [nm]")
    ax.set_ylabel(r"$R / R_{\mathrm{zonder\ laag}} - 1$  [%]")
    ax.set_title("Damascene-barrière (onder + zijkanten)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.show()
    return dR

# Linermaterialen: naam -> geleidbaarheid [S/m] (orde van grootte, bronnen vermelden!)
LINERS = {
    "TaN": 5e5,
    "Ta":  4e6,
    "Ru":  1.3e7,
}


def fig_liners(d_um=0.1, n_freq=16, path="results/c_liners.png"):
    """Extra weerstand (%) t.o.v. zuiver koper voor verschillende linermaterialen,
    damascene-configuratie, zelfde dikte d. Alle materialen niet-magnetisch (mu = mu0)."""
    freqs = np.logspace(6, 11, n_freq)
    res0, *_ = solve_reference(freqs)

    print(f"\n=== Linermaterialen, damascene, d = {d_um * 1e3:.0f} nm ===")
    print(f"{'materiaal':>9} | {'sigma [S/m]':>11} | {'dR @1MHz':>9} {'dR @100GHz':>11}")
    fig, ax = plt.subplots(figsize=(5.5, 4), constrained_layout=True)
    for name, sigma_b in LINERS.items():
        res, *_ = solve_layered(d_um, freqs, sigma_b=sigma_b, bottom=True, sides=True)
        dR = (res.R / res0.R - 1) * 100
        print(f"{name:>9} | {sigma_b:11.1e} | {dR[0]:8.2f}% {dR[-1]:10.2f}%")
        ax.semilogx(freqs, dR, marker="o", ms=3, label=f"{name} (σ = {sigma_b:.1e} S/m)")

    ax.set_xlabel("f [Hz]")
    ax.set_ylabel(r"$R / R_{\mathrm{zonder\ laag}} - 1$  [%]")
    ax.set_title(f"Damascene-liner, d = {d_um * 1e3:.0f} nm", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.show()


if __name__ == "__main__":
    check_fallback()
    check_dc_parallel()
    check_hf()
    check_convergence()
    fig_configs()
    fig_current()
    fig_thickness()
    fig_liners()