"""Studie (b): alle afgeleide getallen van sectie 4 van het verslag (zonder figuren).

Berekent opnieuw de sweeps uit study_b.py (zonder te plotten) en drukt per paragraaf de getallen af die niet
rechtstreeks uit de tabellen van study_b.py komen: P_eff, het 1D-plaatmodel, hellingen, begin van het
skineffect, verhoudingen, enz. De tabellen van de sweeps worden daarbij nog eens afgedrukt.
Uitvoeren: python -m scripts.study_b_getallen   (ongeveer 2 minuten)
"""

import numpy as np
from src.solver import compute_rl, assemble_inductance_matrix, solve_rl
from src.geometry import make_mesh, UM
from src.physics import r_dc, skin_depth, freq_for_depth
from src.reference import l_external_reference, C0
from scripts.study_b import (W, T, H, F_MAX, F_HIGH, J_GEO, choose_mesh, onset_frequency,
                             freq_sweep, geometry_sweep, geometry_freq_sweep)


def bottom_top_ratio(mesh, J_abs):
    """Verhouding van het oppervlaktegewogen gemiddelde van |J| in de onderste (grondvlakzijde) en de bovenste rij cellen"""
    grid = J_abs.reshape(mesh.nx, mesh.ny)            # index k = i*ny + j
    a = mesh.alpha.reshape(mesh.nx, mesh.ny)
    bottom = np.sum(grid[:, 0] * a[:, 0]) / np.sum(a[:, 0])
    top = np.sum(grid[:, -1] * a[:, -1]) / np.sum(a[:, -1])
    return bottom / top


def plate_model(f, t=T * UM):
    """
    1D-plaatmodel (dikte t, veld komt van twee zijden binnen), indicatieve vergelijking voor de strip.
    Met x = gamma*t/2 en gamma = (1+j)/delta: R/R_DC = Re[x/tanh(x)], J(midden)/J_DC = x/sinh(x),
    J(oppervlak)/J_DC = x/tanh(x). Geeft (R/R_DC, |J(midden)|/J_DC, |J(oppervlak)|/J_DC).
    """
    x = (1 + 1j) / skin_depth(f) * t / 2
    return (x / np.tanh(x)).real, abs(x / np.sinh(x)), abs(x / np.tanh(x))


def current_density_rows(f=F_HIGH, values=J_GEO):
    """max, min en onder/boven van |J_z|/J_DC bij frequentie f voor de geometrie\u00ebn van J_GEO (zonder figuur)"""
    rows = []
    for name, vals in values.items():
        for v in vals:
            geo = {"w": W, "t": T, "h": H}
            geo[name] = v
            nx, ny, *_ = choose_mesh(geo["w"], geo["t"], geo["h"], f)
            mesh = make_mesh(geo["w"], geo["t"], geo["h"], nx=nx, ny=ny)
            res = solve_rl(mesh, assemble_inductance_matrix(mesh), [f])
            Jn = np.abs(res.J[0]) * geo["w"] * UM * geo["t"] * UM        # |J| / J_DC met J_DC = 1 / (w t)
            rows.append(dict(name=name, v=v, geo=dict(geo), max=Jn.max(), min=Jn.min(),
                             ratio=bottom_top_ratio(mesh, Jn)))
    return rows


def report_numbers(res, mesh, out_geo, out_gf, jrows):
    """
    Drukt alle afgeleide getallen af die in sectie 4 van het verslag staan en niet rechtstreeks uit de
    andere functies komen, per paragraaf. res, mesh: freq_sweep(); out_geo: geometry_sweep();
    out_gf: geometry_freq_sweep(); jrows: current_density_geometry().
    """
    f, R_dc = res.freqs, r_dc(W, T)
    Rn, L = res.R / R_dc, res.L * 1e9
    J_dc = 1.0 / (W * UM * T * UM)
    Jn = np.abs(res.J) / J_dc
    L_ext = l_external_reference(W * UM, H * UM, T * UM) * 1e9
    idx = lambda fr: int(np.argmin(np.abs(np.log10(f) - np.log10(fr))))
    p_eff = lambda fr, rn, w=W, t=T: (w * UM * t * UM) / (skin_depth(fr) * rn) / UM    # [um]

    # ---------------- 4.1 ----------------
    print("\n=== Getallen voor het verslag: 4.1 frequentieafhankelijkheid (referentiegeometrie) ===")
    print(f"R(1 MHz)/R_DC - 1 = {Rn[0] - 1:.1e} | lambda0 bij {F_MAX / 1e9:g} GHz = {C0 / F_MAX * 1e3:.2f} mm")
    print(f"{'f [GHz]':>9} {'delta [um]':>11} {'R/R_DC':>8} {'L [nH/m]':>9} {'P_eff [um]':>11}")
    for fr in (1e6, 1e9, 10 ** 9.5, 1e10, 10 ** 10.5, 1e11):
        i = idx(fr)
        pe = f"{p_eff(f[i], Rn[i]):11.2f}" if skin_depth(f[i]) < T * UM / 2 else f"{'-':>11}"   # enkel zinvol als delta < t/2
        print(f"{f[i] / 1e9:9.3f} {skin_depth(f[i]) / UM:11.3f} {Rn[i]:8.3f} {L[i]:9.2f} {pe}")
    print("begin (R/R_DC = niveau): " + ", ".join(f"{lvl:g} bij {onset_frequency(f, Rn, lvl) / 1e9:.2f} GHz"
                                                 for lvl in (1.1, 1.5, 2.0, 3.0)))
    f_w, f_t = freq_for_depth(W * UM / 2), freq_for_depth(T * UM / 2)
    q = solve_rl(mesh, assemble_inductance_matrix(mesh), [f_w, f_t])
    for lab, fr, k in (("delta = w/2", f_w, 0), ("delta = t/2", f_t, 1)):
        print(f"{lab}: f = {fr / 1e9:.3f} GHz | R/R_DC = {q.R[k] / R_dc:.3f} | L = {q.L[k] * 1e9:.2f} nH/m")
    slope = lambda a, b: np.log(Rn[idx(b)] / Rn[idx(a)]) / np.log(f[idx(b)] / f[idx(a)])
    print(f"helling log R - log f: 10-100 GHz = {slope(1e10, 1e11):.2f} | 31.6-100 GHz = {slope(10 ** 10.5, 1e11):.2f}")
    print(f"L: {L[0]:.2f} -> {L[-1]:.2f} nH/m (daling {L[0] - L[-1]:.1f} nH/m = {100 * (L[0] - L[-1]) / L[0]:.1f} %) | "
          f"L_ext (Hammerstad) = {L_ext:.2f} nH/m, afwijking van L(max f) = {100 * (L[-1] - L_ext) / L_ext:+.2f} %")
    big, _ = compute_rl(W, T, H, [F_MAX], nx=30, ny=18)
    print(f"rooster 24x16 tegenover 30x18 bij {F_MAX / 1e9:g} GHz: dR = {100 * abs(res.R[-1] - big.R[0]) / big.R[0]:.3f} %, "
          f"dL = {100 * abs(res.L[-1] - big.L[0]) / big.L[0]:.3f} %")
    print("1D-plaatmodel tegenover de strip:")
    print(f"{'f [GHz]':>9} {'R/R_DC plaat':>13} {'R/R_DC strip':>13} {'J midden plaat':>15} {'J opp. plaat':>13}")
    for fr, rn_strip in ((1e9, Rn[idx(1e9)]), (f_t, q.R[1] / R_dc), (1e10, Rn[idx(1e10)]), (1e11, Rn[idx(1e11)])):
        rp, jc, js = plate_model(fr)
        print(f"{fr / 1e9:9.3f} {rp:13.3f} {rn_strip:13.3f} {jc:15.3f} {js:13.2f}")

    # ---------------- 4.2 ----------------
    print("\n=== Getallen voor het verslag: 4.2 stroomdichtheid (referentiegeometrie) ===")
    for fr in (1e10, 1e11):
        i = idx(fr)
        print(f"{fr / 1e9:g} GHz: max |J|/J_DC = {Jn[i].max():.2f}, min = {Jn[i].min():.3f} (plaatmodel midden: "
              f"{plate_model(fr)[1]:.2f}, oppervlak: {plate_model(fr)[2]:.2f})")
    print(f"onder/boven bij {F_MAX / 1e9:g} GHz = {bottom_top_ratio(mesh, Jn[-1]):.2f}")
    for fr in (1e10, 1e11):
        k = int(np.argmin(Jn[idx(fr)]))
        xc, yc = 0.5 * (mesh.x1[k] + mesh.x2[k]), 0.5 * (mesh.y1[k] + mesh.y2[k]) - H * UM
        print(f"{fr / 1e9:g} GHz: laagste |J| in de cel met middelpunt x = {xc / UM:.2f} um, y - h = {yc / UM:.2f} um "
              f"(midden van de strip: x = 0, y - h = {T / 2:g} um)")

    # ---------------- 4.3: R en L tegen de geometrie ----------------
    print("\n=== Getallen voor het verslag: 4.3 R en L tegen de geometrie (geometry_sweep) ===")
    get = lambda name, v: next(r for r in out_geo[name] if abs(r["v"] - v) < 1e-9)
    info = {}
    print(f"{'geom':>8} {'R_low':>8} {'R_high':>8} {'R/R_DC':>7} {'P_geo':>6} {'P_eff':>6} {'Pe/Pg':>6} "
          f"{'L_low':>7} {'L_high':>7} {'dL':>6} {'dL/L_low':>9}")
    for name in ("w", "t", "h"):
        for r in out_geo[name]:
            g = r["geo"]
            rn = r["R"][1] / r_dc(g["w"], g["t"])
            pg, pe = 2 * (g["w"] + g["t"]), p_eff(F_HIGH, rn, g["w"], g["t"])
            dL = (r["L"][0] - r["L"][1]) * 1e9
            info[(name, r["v"])] = dict(rn=rn, pg=pg, pe=pe, dL=dL, g=g)
            print(f"{name + '=' + format(r['v'], 'g'):>8} {r['R'][0]:8.1f} {r['R'][1]:8.1f} {rn:7.2f} {pg:6.1f} {pe:6.2f} "
                  f"{pe / pg:6.2f} {r['L'][0] * 1e9:7.2f} {r['L'][1] * 1e9:7.2f} {dL:6.1f} {100 * dL / (r['L'][0] * 1e9):8.1f}%")
    ex = [("w", 1.0), ("w", 10.0), ("t", 1.0), ("t", 10.0), ("h", 1.0), ("h", 10.0), ("w", 4.0)]   # rijen van de verslagtabel
    pr = [info[k]["pe"] / info[k]["pg"] for k in ex]
    dls = [info[k]["dL"] for k in ex]
    print(f"P_eff/P_geo over de verslagtabel: min {min(pr):.2f}, max {max(pr):.2f} (zonder t=10: "
          f"{min(info[k]['pe'] / info[k]['pg'] for k in ex if k != ('t', 10.0)):.2f}-"
          f"{max(info[k]['pe'] / info[k]['pg'] for k in ex if k != ('t', 10.0)):.2f}) | dL over de tabel: {min(dls):.0f}-{max(dls):.0f} nH/m")
    Rh = lambda n, v: get(n, v)["R"][1]
    Ll = lambda n, v: get(n, v)["L"][0] * 1e9
    print(f"R(100 GHz): w 1->10 factor {Rh('w', 1.0) / Rh('w', 10.0):.2f} (omtrek factor {info[('w', 10.0)]['pg'] / info[('w', 1.0)]['pg']:.2f}) | "
          f"t 1->10 factor {Rh('t', 1.0) / Rh('t', 10.0):.2f} (omtrek factor {info[('t', 10.0)]['pg'] / info[('t', 1.0)]['pg']:.2f})")
    print(f"R(100 GHz) met h: 1->10 {100 * (Rh('h', 10.0) - Rh('h', 1.0)) / Rh('h', 1.0):+.1f} % | 8->10 "
          f"{100 * (Rh('h', 10.0) - Rh('h', 8.0)) / Rh('h', 8.0):+.2f} % | P_eff h=1: {info[('h', 1.0)]['pe']:.1f} um, h=10: {info[('h', 10.0)]['pe']:.1f} um")
    print(f"L(1 MHz): h 1->10 factor {Ll('h', 10.0) / Ll('h', 1.0):.2f} | t 1->10 {100 * (Ll('t', 10.0) - Ll('t', 1.0)) / Ll('t', 1.0):+.1f} % | "
          f"w 1->10 factor {Ll('w', 1.0) / Ll('w', 10.0):.2f}")
    print(f"relatieve daling L: h=1 {100 * info[('h', 1.0)]['dL'] / Ll('h', 1.0):.0f} %, h=10 {100 * info[('h', 10.0)]['dL'] / Ll('h', 10.0):.0f} %")

    # ---------------- 4.3: begin van het skineffect ----------------
    print("\n=== Getallen voor het verslag: 4.3 begin van het skineffect (geometry_freq_sweep) ===")
    print(f"{'geom':>8} {'begin [GHz]':>11} {'begin*w*t':>10} {'delta [um]':>10} {'delta/sqrt(wt)':>15} {'f_c [GHz]':>10} {'begin/f_c':>10} "
          f"{'L_ext':>7} {'L(max f)':>9} {'afw. %':>7}")
    seen, vals = set(), []
    for name in ("w", "t", "h"):
        for r in out_gf[name]:
            g = r["geo"]
            key = (g["w"], g["t"], g["h"])
            if key in seen:
                continue
            seen.add(key)
            on = r["f_on"]
            dL = (r["res"].L[0] - r["res"].L[-1])
            fc = r_dc(g["w"], g["t"]) / (2 * np.pi * dL)
            Lx = l_external_reference(g["w"] * UM, g["h"] * UM, g["t"] * UM) * 1e9
            Lh = r["res"].L[-1] * 1e9
            vals.append((on * g["w"] * g["t"] / 1e9, on / fc))
            print(f"{name + '=' + format(r['v'], 'g'):>8} {on / 1e9:11.2f} {on * g['w'] * g['t'] / 1e9:10.1f} "
                  f"{skin_depth(on) / UM:10.2f} {skin_depth(on) / UM / np.sqrt(g['w'] * g['t']):15.2f} {fc / 1e9:10.2f} {on / fc:10.2f} "
                  f"{Lx:7.2f} {Lh:9.2f} {100 * (Lh - Lx) / Lx:+7.1f}")
    print(f"{len(vals)} verschillende geometrieen: begin*w*t = {min(v[0] for v in vals):.1f}-{max(v[0] for v in vals):.1f} GHz um^2, "
          f"begin/f_c = {min(v[1] for v in vals):.2f}-{max(v[1] for v in vals):.2f}")
    on = lambda n, v: next(r for r in out_gf[n] if abs(r['v'] - v) < 1e-9)["f_on"]
    print(f"begin: t 2->10 factor {on('t', 2.0) / on('t', 10.0):.1f} | w 4->10 factor {on('w', 4.0) / on('w', 10.0):.2f} | "
          f"bereik {min(r['f_on'] for n in out_gf for r in out_gf[n]) / 1e9:.2f}-{max(r['f_on'] for n in out_gf for r in out_gf[n]) / 1e9:.1f} GHz")

    # ---------------- 4.4 ----------------
    print("\n=== Getallen voor het verslag: 4.4 stroomdichtheid per geometrie ===")
    print(f"{'geom':>8} {'h/w':>6} {'onder/boven':>12} {'max':>7} {'R/R_DC':>7} {'max/(R/R_DC)':>13}")
    rat = []
    for jr in jrows:
        g = jr["geo"]
        rn = info[(jr["name"], jr["v"])]["rn"]
        rat.append(jr["max"] / rn)
        print(f"{jr['name'] + '=' + format(jr['v'], 'g'):>8} {g['h'] / g['w']:6.2f} {jr['ratio']:12.2f} {jr['max']:7.2f} {rn:7.2f} {jr['max'] / rn:13.2f}")
    print(f"max/(R/R_DC): {min(rat):.1f}-{max(rat):.1f}")


if __name__ == "__main__":
    res, mesh = freq_sweep()                 # referentiegeometrie, 1 MHz - 100 GHz
    out_gf = geometry_freq_sweep()           # R(f), L(f) per geometrie
    out_geo = geometry_sweep()               # R en L bij 1 MHz en 100 GHz per geometrie
    jrows = current_density_rows()           # max, min en onder/boven van |J| per geometrie
    report_numbers(res, mesh, out_geo, out_gf, jrows)