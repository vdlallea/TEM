"""Studie (b): invloed van frequentie en geometrie op R, L en J_z."""

import time
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from src.solver import compute_rl,assemble_inductance_matrix, solve_rl
from src.geometry import make_mesh, UM
from src.physics import r_dc, skin_depth, freq_for_depth
from src.plotting import plot_current_density
from src.reference import l_external_reference
from matplotlib.ticker import ScalarFormatter, NullFormatter
from matplotlib.colors import LogNorm
from matplotlib.ticker import ScalarFormatter, NullFormatter, FuncFormatter

# Referentiegeometrie in micrometer
W, T, H = 4.0, 2.0, 3.0

# -----MeshCheck-----
# Gekozen meshwaarden, ervoor stond hier 24,16. nieuwe waarden uit conv study
NX, NY = 30, 18 

# -----Frequentiesweep-----
# Frequentiebereik voor sweep in Hz
F_MIN, F_MAX = 1e6, 1e11  

# -----J_maps-----
# Frequenties waarop J_maps worden geplot
FREQS_J = (1e6, 1e9, 1e10, 1e11)
FREQ_LABELS = {1e6: "1 MHz", 1e9: "1 GHz", 1e10: "10 GHz", 1e11: "100 GHz"}

# -----Geometriesweep-----
# Waarden afmetingen van geometrie (w,t en h)
GEO_VALUES = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0)   # [um]
# Voor elke geometrie worden R en L bepaald bij deze frequenties
F_LOW, F_HIGH = 1e6, 1e11
# Mesh wordt per geometrie gekozen zodat er minstens 3 cellen in skindepth liggen
MIN_CELLS = 3
# Geometrieën voor de J-kaarten: uiterste waarden + referentie per parameter
J_GEO = {"w": (1.0, 4.0, 10.0), "t": (1.0, 2.0, 10.0), "h": (1.0, 3.0, 10.0)}

def mesh_check(freqs=(1e9, 1e11), meshes=((8, 6), (16, 12), (24, 16), (30, 18), (36, 22), (40, 28))):
    """
    Toon R en L voor steeds fijnere meshes (nx, ny) bij frequentie= 1 GHz en = 100 GHz
    Geeft indicatie over extra nauwkeurigheid in trade-off met rekentijd
    """

    for nx, ny in meshes:
        t0 = time.time()
        res, _ = compute_rl(W, T, H, list(freqs), nx=nx, ny=ny)
        dt = time.time() - t0
        print(f"nx={nx:2d} ny={ny:2d} N={nx*ny:4d} | "
              f"R = {np.round(res.R, 1)} Ohm/m | "
              f"L = {np.round(res.L * 1e9, 2)} nH/m | {dt:.2f} s")


def skin_check(freqs=(1e9, 1e10, 1e11), nx=NX, ny=NY):
    """
    Toon hoeveel cellen binnen één skindiepte van de rand liggen bij meshkeuze (nx=NX,ny=NY)
    Frequentieafhankelijk
    """
    mesh = make_mesh(W, T, H, nx=nx, ny=ny)
    for f in freqs:
        d = skin_depth(f)
        # xe/ye zijn de echte celranden (ongelijk verdeeld door clustering)
        # We tellen de randen binnen afstand d van de linker-/onderkant
        # n randen sluiten n-1 hele cellen in, vandaar de -1
        # Aan de andere kant is het aantal gelijk, want de cosinusclustering is symmetrisch
        n_x = int(np.sum(mesh.xe - mesh.xe[0] <= d)) - 1
        n_y = int(np.sum(mesh.ye - mesh.ye[0] <= d)) - 1
        # Als d >= w/2 of t/2 overlappen de lagen van beide kanten
        # en zegt het aantal niets meer (dan reikt het veld tot over het midden)
        print(f"f={f:.0e} Hz | delta = {d / UM:.3f} um | "
              f"kleinste cel x/y = {(mesh.xe[1] - mesh.xe[0]) / UM:.4f}/"
              f"{(mesh.ye[1] - mesh.ye[0]) / UM:.4f} um | "
              f"cellen in delta: x={n_x}, y={n_y}")


def freq_sweep(n_freq: int = 61):   
    """
    R(f), L(f), J(f) voor de referentiegeometrie
    Standaardwaarde n_freq: 61 frequentiewaarden in een sweep (12 intervallen per decade in standaardfrequentiebereik)
    """
    mesh = make_mesh(W, T, H, nx=NX, ny=NY)
    Lbar = assemble_inductance_matrix(mesh)   # één keer: hangt niet van f af
    freqs = np.logspace(np.log10(F_MIN), np.log10(F_MAX), n_freq)
    return solve_rl(mesh, Lbar, freqs), mesh


def plot_freq_sweep(res, path="results/b_freq.png"):
    """
    Drie panelen tegen f: R/R_DC (log-log), L en L_int.
    L = L_ext + L_int. L_ext (Hammerstad) is frequentie-onafhankelijk; L_int is het
    deel dat uit het veld in het koper komt en daalt met de frequentie.
    """
    R_norm = res.R / r_dc(W, T)
    L_ext = l_external_reference(W * UM, H * UM, T * UM)
    L_int = res.L - L_ext

    fig, (ax_R, ax_L, ax_I) = plt.subplots(1, 3, figsize=(15, 4))

    ax_R.loglog(res.freqs, R_norm, label="R / R_DC")
    # hulplijn met helling 1/2 (skin-effect: R ~ sqrt(f)), door het laatste punt
    f_guide = res.freqs[res.freqs >= 1e10]
    ax_R.loglog(f_guide, R_norm[-1] * np.sqrt(f_guide / res.freqs[-1]),
                color="tab:red", linewidth=1, label=r"helling 1/2 ($\propto\sqrt{f}$)")
    ax_R.set_ylabel("R / R_DC [-]")
    # leesbare y-ticks op de log-as
    ax_R.set_yticks([1, 1.5, 2, 3, 4])
    ax_R.yaxis.set_major_formatter(ScalarFormatter())
    ax_R.yaxis.set_minor_formatter(NullFormatter())

    ax_L.semilogx(res.freqs, res.L * 1e9, "o-", label="L (oplosser)")
    ax_L.axhline(L_ext * 1e9, ls=":", color="k", linewidth=1, label=r"$L_{ext}$ (Hammerstad)")
    ax_L.set_ylabel("L [nH/m]")
    ax_L.legend(fontsize=8)

    ax_I.semilogx(res.freqs, L_int * 1e9, "o-")
    ax_I.set_ylabel(r"$L_{int} = L - L_{ext}$ [nH/m]")

    # Markeringen bij de frequenties waar delta = t/2 (y-richting) en delta = w/2 (x-richting).
    # Het veld komt van alle vier de zijden binnen, het midden is
    # pas afgeschermd als delta kleiner is dan beide halve afmetingen, dus bij
    # f > max(f(skindepth=t/2), f(skindepth=w/2)) begint stroom naar randen gedrukt te worden
    # Geleidelijke overgang, geen scherpe grens
    markers = [(r"$\delta = t/2$", T * UM / 2, "--"),
               (r"$\delta = w/2$", W * UM / 2, "-.")]
    for ax in (ax_R, ax_L, ax_I):
        ax.set_xlabel("f [Hz]")
        ax.grid(True, which="both", alpha=0.3)
        for label, depth, style in markers:
            ax.axvline(freq_for_depth(depth), color="gray", linestyle=style, label=label if ax is ax_R else None)

    ax_R.legend(loc="upper left", fontsize=8)

    Path(path).parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.show()


def current_density_maps(path="results/b_current.png"):
    """|J_z|/J_DC over de doorsnede bij enkele frequenties (log-schaal, grijs = uniform)"""
    mesh = make_mesh(W, T, H, nx=NX, ny=NY)
    Lbar = assemble_inductance_matrix(mesh)
    res = solve_rl(mesh, Lbar, FREQS_J)            # I_tot = 1 A
    J_dc = 1.0 / (W * UM * T * UM)                 # uniforme stroomdichtheid [A/m^2]
    J_norm = np.abs(res.J) / J_dc                  # rijen <-> frequenties
    lim = max(J_norm.max(), 1.0 / J_norm.min())    # symmetrisch rond 1 (op log-schaal)

    for f, Jn in zip(res.freqs, J_norm):
        print(f"f = {f:.0e} Hz | max |J|/J_DC = {Jn.max():6.2f} | min = {Jn.min():6.3f}")

    fig, axes = plt.subplots(1, len(FREQS_J), figsize=(14, 3.2), constrained_layout=True)
    for ax, f, J in zip(axes, res.freqs, res.J):
        pcm = plot_current_density(mesh, J / J_dc, ax, title=FREQ_LABELS.get(f, f"{f:.0e} Hz"))
        pcm.set_cmap("coolwarm")                            # blauw < 1 < rood, grijs = uniform
        pcm.set_norm(LogNorm(vmin=1.0 / lim, vmax=lim))     # 1 (grijs) in het midden van de log-schaal

    cbar = fig.colorbar(pcm, ax=axes.tolist(), label=r"$|J_z| / J_{DC}$")
    cbar.set_ticks([0.1, 0.3, 1, 3, 10])
    cbar.ax.yaxis.set_major_formatter(ScalarFormatter())
    cbar.ax.minorticks_off()

    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.show()

def cells_in_delta(mesh, delta):
    """Aantal hele cellen binnen afstand delta van de linker- en onderkant"""
    n_x = int(np.sum(mesh.xe - mesh.xe[0] <= delta)) - 1
    n_y = int(np.sum(mesh.ye - mesh.ye[0] <= delta)) - 1
    return n_x, n_y


def choose_mesh(w, t, h, f, min_cells=MIN_CELLS, start=(NX, NY), step=4, max_n=1000):
    """
    Verfijn (nx, ny) vanaf `start` tot minstens `min_cells` cellen binnen delta(f) liggen
    Start via MeshCheck bepaald en volstaat bij lagere frequenties voor skindepth + trade-off: snelheid en nauwkeurigheid R, L
    Bij hogere frequenties kan het nodig zijn om de mesh te vergroten om de skindepth goed te simuleren
    """
    delta = skin_depth(f)
    nx, ny = start
    while True:
        mesh = make_mesh(w, t, h, nx=nx, ny=ny)
        c_x, c_y = cells_in_delta(mesh, delta)
        ok = c_x >= min_cells and c_y >= min_cells
        if ok or mesh.n_cells >= max_n:
            return nx, ny, c_x, c_y, ok
        if c_x < min_cells:
            nx += step
        if c_y < min_cells:
            ny += step


def geometry_sweep(values=GEO_VALUES, f_low=F_LOW, f_high=F_HIGH):
    """R, L en J bij f_low en f_high, met w, t en h om beurt gevarieerd"""
    out = {}
    for name in ("w", "t", "h"):
        rows = []
        for v in values:
            geo = {"w": W, "t": T, "h": H}
            geo[name] = v
            nx, ny, c_x, c_y, ok = choose_mesh(geo["w"], geo["t"], geo["h"], f_high)
            t0 = time.time()
            mesh = make_mesh(geo["w"], geo["t"], geo["h"], nx=nx, ny=ny)
            res = solve_rl(mesh, assemble_inductance_matrix(mesh), [f_low, f_high])
            # stroomconcentratie bij f_high: max|J| gedeeld door J_DC = I / (w t)
            J_dc = 1.0 / (geo["w"] * UM * geo["t"] * UM)
            jpeak = np.abs(res.J[1]).max() / J_dc
            rows.append(dict(v=v, R=res.R, L=res.L, nx=nx, ny=ny, n=mesh.n_cells, c_x=c_x, c_y=c_y, ok=ok, t=time.time() - t0, geo=dict(geo), jpeak=jpeak))
        out[name] = rows
        print(f"\n--- {name} varieert (andere: w={W}, t={T}, h={H} um) ---")
        print(f"{name:>5} | mesh   N | cellen in delta | R_low   R_high [Ohm/m] | "
              f"R_high/R_DC | L_low  L_high [nH/m] | Jmax/JDC | tijd")
        for r in rows:
            g = r["geo"]
            rdc = r_dc(g["w"], g["t"])
            flag = "" if r["ok"] else "  (!)"
            print(f"{r['v']:5.1f} | {r['nx']:2d}x{r['ny']:2d} {r['n']:4d} | {r['c_x']}/{r['c_y']}{flag} | "
                  f"{r['R'][0]:9.1f} {r['R'][1]:9.1f} | {r['R'][1] / rdc:6.2f} | "
                  f"{r['L'][0] * 1e9:7.2f} {r['L'][1] * 1e9:7.2f} | {r['jpeak']:8.2f} | {r['t']:.1f}s")
    return out


def plot_geometry_sweep(out, path="results/b_geometry.png"):
    """R, L en Jmax/JDC tegen w, t en h (telkens één parameter varieert, de andere staan vast)"""
    lab_lo = f"{F_LOW / 1e6:g} MHz"
    lab_hi = f"{F_HIGH / 1e9:g} GHz"
    fig, axes = plt.subplots(3, 3, figsize=(12, 9.5), constrained_layout=True)
    for j, name in enumerate(("w", "t", "h")):
        rows = out[name]
        v = np.array([r["v"] for r in rows])
        R_lo = np.array([r["R"][0] for r in rows])
        R_hi = np.array([r["R"][1] for r in rows])
        L_lo = np.array([r["L"][0] for r in rows]) * 1e9
        L_hi = np.array([r["L"][1] for r in rows]) * 1e9
        R_dc = np.array([r_dc(r["geo"]["w"], r["geo"]["t"]) for r in rows])
        jpeak = np.array([r["jpeak"] for r in rows])

        # R: log-log voor w en t (machtswet), enkel log-x voor h (R hangt er nauwelijks van af)
        draw = axes[0, j].semilogx if name == "h" else axes[0, j].loglog
        draw(v, R_lo, "o-", label=lab_lo)
        draw(v, R_hi, "s-", label=lab_hi)
        draw(v, R_dc, "k:", linewidth=1, label=r"$R_{DC} = 1/(\sigma w t)$")
        axes[0, j].set_ylabel(r"R [$\Omega$/m]")

        axes[1, j].semilogx(v, L_lo, "o-")
        axes[1, j].semilogx(v, L_hi, "s-")
        axes[1, j].set_ylabel("L [nH/m]")

        # stroomconcentratie bij de hoge frequentie
        axes[2, j].plot(v, jpeak, "o-")
        axes[2, j].set_ylabel(rf"$\max|J_z|/J_{{DC}}$ bij {lab_hi} [-]")

        for ax in axes[:, j]:
            ax.set_xlabel(f"{name} [µm]")
            ax.grid(True, which="both", alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.show()

def current_density_geometry(f=F_HIGH, values=J_GEO, path="results/b_current_geometry.png"):
    """|J_z|/J_DC bij frequentie f voor uiterste en referentiewaarden van w, t en h.
    Mesh per geometrie via choose_mesh; vaste kleurschaal 1/30 ... 30 (log, grijs = uniform)."""
    cases = []
    print(f"f = {f:.0e} Hz, delta = {skin_depth(f) / UM:.3f} um")
    print(f"{'param':>5} {'waarde':>6} | {'mesh':>7} | max/JDC  min/JDC | onder/boven")
    for name, vals in values.items():
        for v in vals:
            geo = {"w": W, "t": T, "h": H}
            geo[name] = v
            nx, ny, _, _, ok = choose_mesh(geo["w"], geo["t"], geo["h"], f)
            mesh = make_mesh(geo["w"], geo["t"], geo["h"], nx=nx, ny=ny)
            res = solve_rl(mesh, assemble_inductance_matrix(mesh), [f])
            J_dc = 1.0 / (geo["w"] * UM * geo["t"] * UM)
            Jn = np.abs(res.J[0]) / J_dc
            grid = Jn.reshape(mesh.nx, mesh.ny)            # index k = i*ny + j
            a = mesh.alpha.reshape(mesh.nx, mesh.ny)
            bottom = np.sum(grid[:, 0] * a[:, 0]) / np.sum(a[:, 0])    # grondvlakzijde
            top = np.sum(grid[:, -1] * a[:, -1]) / np.sum(a[:, -1])
            print(f"{name:>5} {v:6.1f} | {nx:2d}x{ny:2d}{'' if ok else '(!)'} | "
                  f"{Jn.max():8.2f} {Jn.min():8.3f} | {bottom / top:6.2f}")
            cases.append((name, v, mesh, Jn, geo["h"]))

    lim = 30.0   # vaste schaal: extreme minima (t = 10 um) verzadigen donkerblauw
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), constrained_layout=True)
    for ax, (name, v, mesh, Jn, h) in zip(axes.ravel(), cases):
        pcm = ax.pcolormesh(mesh.xe / UM, (mesh.ye - h * UM) / UM,
                            Jn.reshape(mesh.nx, mesh.ny).T, shading="flat",
                            cmap="coolwarm", norm=LogNorm(vmin=1 / lim, vmax=lim))
        ax.set_aspect("equal")
        ax.set_title(f"{name} = {v:g} µm", fontsize=9)
        ax.set_xlabel("x [µm]")
        ax.set_ylabel("y − h [µm]")
    cbar = fig.colorbar(pcm, ax=axes.ravel().tolist(), label=r"$|J_z| / J_{DC}$")
    cbar.set_ticks([0.1, 0.3, 1, 3, 10, 30])
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    cbar.ax.minorticks_off()
    Path(path).parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.show()

def refinement_check(cases=(("w", 10.0), ("t", 10.0)), factor=1.5, f=F_HIGH):
    """Verfijn de door choose_mesh gekozen mesh met `factor` en vergelijk R en L bij frequentie f"""
    for name, v in cases:
        geo = {"w": W, "t": T, "h": H}
        geo[name] = v
        nx, ny, *_ = choose_mesh(geo["w"], geo["t"], geo["h"], f)
        out = []
        for a, b in ((nx, ny), (round(nx * factor), round(ny * factor))):
            t0 = time.time()
            res, _ = compute_rl(geo["w"], geo["t"], geo["h"], [f], nx=a, ny=b)
            out.append((a, b, res.R[0], res.L[0], time.time() - t0))
        (a0, b0, R0, L0, t_0), (a1, b1, R1, L1, t_1) = out
        print(f"{name}={v:g} | {a0}x{b0} -> {a1}x{b1} | R {R0:.1f} -> {R1:.1f} ({abs(R1 - R0) / R1:.2%}) | "
              f"L {L0 * 1e9:.2f} -> {L1 * 1e9:.2f} ({abs(L1 - L0) / L1:.2%}) | {t_0:.0f} s + {t_1:.0f} s")

def square_mesh_check(freq=1e11, meshes=((24, 16), (24, 12), (32, 16), (30, 15), (30, 18), (40, 20))):
    """
    Test of cellen met nx/ny ~ w/t (= 2) beter zijn dan de huidige verhouding (1,5)
    R, L, rekentijd en cellen in delta bij één frequentie (standaard 100 GHz)
    """
    d = skin_depth(freq)
    for nx, ny in meshes:
        t0 = time.time()
        res, mesh = compute_rl(W, T, H, [freq], nx=nx, ny=ny)
        dt = time.time() - t0
        c_x, c_y = cells_in_delta(mesh, d)
        print(f"nx={nx:2d} ny={ny:2d} nx/ny={nx / ny:4.2f} N={nx * ny:4d} | "
              f"R={res.R[0]:8.1f} Ohm/m | L={res.L[0] * 1e9:7.2f} nH/m | "
              f"cellen in delta {c_x}/{c_y} | {dt:.1f} s")

        
if __name__ == "__main__":
    # Een geschikt rooster vinden
    mesh_check()
    # Controleren of er bij het gekozen rooster genoeg cellen in de skin-diepte liggen
    skin_check()
    # R(f), L(f) en L_int(f) over het gekozen frequentiebereik
    res, mesh = freq_sweep()
    plot_freq_sweep(res)
    # Stroomdichtheid bij enkele frequenties
    current_density_maps()
    # Geometriesweep: R, L en J bij elke geometrie
    out = geometry_sweep()
    plot_geometry_sweep(out)
    # Optionele extra checks, los uit te voeren:
    # current_density_geometry()
    # refinement_check()
    # square_mesh_check()
