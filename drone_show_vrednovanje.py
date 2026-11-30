"""
drone_show_vrednovanje.py - vrednovanje algoritma bez ROS-a i Gazeba
(diplomski rad, FSB Zagreb, 2026.).

Datoteka objedinjuje:
    tracking_sim - samostalna simulacija praćenja (PD regulator, vjetar, kašnjenje, šum)
    evaluation   - metrike točnosti, sinkronizacije, sigurnosti i skalabilnosti
    plots        - slike za rad i animacija predstave

Koristi jezgru iz datoteke drone_show_jezgra.py, koja mora biti u istoj mapi.
Funkcije za crtanje koje bi se imenom poklopile s funkcijama za računanje
preimenovane su: plot_assignment_comparison i plot_scalability.
"""


from __future__ import annotations

import time
from dataclasses import dataclass

import matplotlib
import numpy as np
from scipy.spatial.distance import pdist

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib import animation                     # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402
from matplotlib.patches import Patch                 # noqa: E402

from drone_show_jezgra import (                      # noqa: E402
    METHOD_NAMES, PEAK_ACC, PEAK_VEL, assign, ground_grid, min_jerk,
    pairwise_min_separation, screen, sphere, transition_duration,
)


# ============================================================================
# SAMOSTALNA SIMULACIJA PRAĆENJA (tracking_sim)
# ============================================================================
# Jednostavna dinamička simulacija leta roja (bez ROS-a i Gazeba).
#
# Služi za vrednovanje algoritma u uvjetima koji nisu idealni: plan predstave
# daje referentni položaj, brzinu i ubrzanje, a svaki dron ih prati regulatorom.
# Model jednog drona (po svakoj osi):
#
#     a_cmd  = a_ref + Kp (p_ref - p_mjereno) + Kd (v_ref - v)   (PD + unaprijedna veza)
#     |a_cmd| <= a_lim                                          (ograničenje potiska)
#     tau * da/dt = a_cmd - a                                   (kašnjenje stava/motora)
#     dv/dt = a + w                                             (w = vjetar)
#     dp/dt = v
#
# Smetnje:
#   * vjetar w: zajednički nalet (Ornstein-Uhlenbeckov proces) + lokalna turbulencija
#   * mjerenje položaja: Gaussov šum (RTK-GNSS, reda veličine nekoliko cm)
#
# Ovo nije zamjena za Gazebo, nego brza provjera algoritma i plan B ako
# Gazebo na računalu ne radi.


@dataclass
class TrackingParams:
    dt: float = 0.02            # korak simulacije [s]
    omega: float = 2.5          # vlastita frekvencija regulatora [rad/s]
    zeta: float = 0.8           # prigušenje regulatora
    tau: float = 0.15           # vremenska konstanta kašnjenja [s]
    a_lim: float = 6.0          # najveće ubrzanje koje dron može ostvariti [m/s^2]
    wind_mean: tuple = (0.15, 0.05, 0.0)   # srednji vjetar kao ubrzanje [m/s^2]
    wind_sigma: float = 0.25    # jakost naleta [m/s^2]
    wind_tau: float = 3.0       # trajanje naleta [s]
    turb_sigma: float = 0.15    # lokalna turbulencija po dronu [m/s^2]
    noise_sigma: float = 0.02   # šum mjerenja položaja [m]
    seed: int = 0

    @property
    def kp(self):
        return self.omega ** 2

    @property
    def kd(self):
        return 2 * self.zeta * self.omega


def simulate_tracking(plan, params: TrackingParams | None = None, log_dt=0.05):
    """Simulira let cijele predstave.

    Vraća (times, P): vremena [s] i stvarne položaje dronova (K, N, 3),
    uzorkovane svakih log_dt sekundi."""
    p = params or TrackingParams()
    rng = np.random.default_rng(p.seed)
    n = plan.n
    st = plan.state(0.0)
    pos = st.pos.copy()
    vel = np.zeros((n, 3))
    acc = np.zeros((n, 3))
    gust = np.zeros(3)
    turb = np.zeros((n, 3))
    wind_mean = np.asarray(p.wind_mean, float)

    steps = int(np.ceil(plan.duration / p.dt))
    every = max(1, int(round(log_dt / p.dt)))
    times, P = [], []
    a_ou = np.exp(-p.dt / p.wind_tau)
    b_ou = np.sqrt(1 - a_ou ** 2)

    for k in range(steps + 1):
        t = k * p.dt
        if k % every == 0:
            times.append(t)
            P.append(pos.copy())
        ref = plan.state(t)
        on_ground = ref.pos[:, 2] < 0.5      # na tlu nema vjetra ni regulacije visine
        meas = pos + rng.normal(0.0, p.noise_sigma, pos.shape)
        a_cmd = ref.acc + p.kp * (ref.pos - meas) + p.kd * (ref.vel - vel)
        norm = np.linalg.norm(a_cmd, axis=1, keepdims=True)
        a_cmd *= np.minimum(1.0, p.a_lim / np.maximum(norm, 1e-9))
        acc += (a_cmd - acc) * (p.dt / p.tau)

        gust = a_ou * gust + b_ou * rng.normal(0.0, p.wind_sigma, 3)
        turb = a_ou * turb + b_ou * rng.normal(0.0, p.turb_sigma, (n, 3))
        wind = wind_mean + gust + turb
        wind[on_ground] = 0.0

        vel += (acc + wind) * p.dt
        pos += vel * p.dt
        ground = on_ground & (np.linalg.norm(ref.vel, axis=1) < 1e-6)
        pos[ground] = ref.pos[ground]        # dron koji stoji na tlu miruje
        vel[ground] = 0.0
        acc[ground] = 0.0
    return np.array(times), np.array(P)


# ============================================================================
# METRIKE VREDNOVANJA (evaluation)
# ============================================================================
# Vrednovanje algoritma (poglavlje s rezultatima).
#
# Metrike:
#   * točnost formiranja uzoraka  - odstupanje dronova od ciljnih točaka dok roj
#                                   stoji u formaciji (RMS, srednje, najveće) i
#                                   pogreška OBLIKA (nakon uklanjanja zajedničkog
#                                   pomaka cijelog roja, npr. zbog vjetra)
#   * vremenska sinkronizacija    - kada svaki dron stigne u formaciju u odnosu na
#                                   planirani trenutak; raspršenje napretka leta
#   * sigurnost                   - najmanja međusobna udaljenost kroz vrijeme
#   * skalabilnost                - vrijeme računanja i sigurnost za sve veći roj
#   * usporedba metoda dodjele    - mađarski algoritam / pohlepna / slučajna
#
# Sve funkcije rade nad nizovima vremena `times` (K,) i položaja `P` (K, N, 3),
# bilo da potječu iz offline simulacije ili iz Gazebo zapisa (evaluate_log.py).


# --------------------------------------------------------------------------
# Točnost formiranja
# --------------------------------------------------------------------------

def formation_accuracy(plan, times, P, settle=0.4):
    """Pogreška položaja dok je roj u formaciji.

    Gleda se zadnjih (1 - settle) trajanja svakog zadržavanja (nakon smirivanja).
    Uzimaju se samo dronovi koji svijetle (dio uzorka)."""
    rows = []
    for seg in plan.segments:
        if seg.kind != "zadrzavanje" or seg.formation is plan.start:
            continue
        mask = (times >= seg.t0 + settle * seg.T) & (times <= seg.t1)
        if not mask.any():
            continue
        act = seg.formation.active[seg.slots]
        e_vec = P[mask][:, act] - seg.p1[act]                 # (K, Na, 3)
        err = np.linalg.norm(e_vec, axis=2)
        shape = np.linalg.norm(e_vec - e_vec.mean(axis=1, keepdims=True), axis=2)
        rows.append(dict(
            formacija=seg.label,
            rms_m=float(np.sqrt(np.mean(err ** 2))),
            srednja_m=float(err.mean()),
            najveca_m=float(err.max()),
            rms_oblika_m=float(np.sqrt(np.mean(shape ** 2))),
        ))
    return rows


# --------------------------------------------------------------------------
# Vremenska sinkronizacija
# --------------------------------------------------------------------------

def arrival_sync(plan, times, P, eps=0.3, min_path=2.0):
    """Vremenska sinkronizacija prijelaza.

    Za svaki dron mjeri se udio prijeđenog puta lambda_i(t) (0 = start, 1 = cilj).
      * kašnjenje: trenutak kad dron prijeđe pola puta minus planirani trenutak
        (t0 + T/2); pozitivno = dron kasni za planom
      * raspon kašnjenja: razlika najkasnijeg i najranijeg drona -> koliko su
        dronovi međusobno NEsinkronizirani
      * raspršenje napretka: najveća standardna devijacija lambda među dronovima
        tijekom prijelaza (idealno 0 %: svi su uvijek na istom udjelu puta)
      * dolazak: trenutak kad pogreška padne ispod eps i više ga ne prijeđe;
        broje se dronovi koji do kraja zadržavanja nisu ušli unutar eps
    """
    rows, lags_all = [], []
    for idx, seg in enumerate(plan.segments):
        if seg.kind != "prijelaz":
            continue
        hold = plan.segments[idx + 1]
        mask = (times >= seg.t0) & (times <= hold.t1)
        tt = times[mask]
        PP = P[mask]
        delta = seg.p1 - seg.p0
        L2 = np.einsum("ij,ij->i", delta, delta)
        # samo dronovi s dovoljno dugim putem (kod kratkih puteva udio puta je
        # previše osjetljiv na vjetar i šum mjerenja)
        moving = np.nonzero(L2 > max(3 * eps, min_path) ** 2)[0]
        if len(moving) == 0:
            continue

        lam = np.einsum("kij,ij->ki", PP[:, moving] - seg.p0[moving],
                        delta[moving]) / L2[moving]                 # (K, M)
        lags = np.full(len(moving), np.nan)
        for m in range(len(moving)):
            above = np.nonzero(lam[:, m] >= 0.5)[0]
            if len(above) and above[0] > 0:
                k = above[0]
                f = (0.5 - lam[k - 1, m]) / max(lam[k, m] - lam[k - 1, m], 1e-12)
                lags[m] = tt[k - 1] + f * (tt[k] - tt[k - 1]) - (seg.t0 + seg.T / 2)

        in_tr = tt <= seg.t1
        spread = float(lam[in_tr].std(axis=1).max()) if in_tr.any() else 0.0

        err = np.linalg.norm(PP[:, moving] - seg.p1[moving], axis=2)
        arrivals = np.full(len(moving), np.nan)
        for m in range(len(moving)):
            out_idx = np.nonzero(err[:, m] >= eps)[0]
            if len(out_idx) == 0:
                arrivals[m] = tt[0]
            elif out_idx[-1] < len(tt) - 1:
                arrivals[m] = tt[out_idx[-1] + 1]
        arr_ok = arrivals[~np.isnan(arrivals)]
        ok = lags[~np.isnan(lags)]
        lags_all.append(ok)
        rows.append(dict(
            prijelaz=seg.label,
            trajanje_s=seg.T,
            srednje_kasnjenje_s=float(ok.mean()) if len(ok) else float("nan"),
            raspon_kasnjenja_s=float(ok.max() - ok.min()) if len(ok) else float("nan"),
            rasprsenje_napretka_posto=100.0 * spread,
            raspon_dolazaka_s=float(arr_ok.max() - arr_ok.min()) if len(arr_ok) else float("nan"),
            nisu_stigli=int(np.isnan(arrivals).sum()),
        ))
    return rows, lags_all


# --------------------------------------------------------------------------
# Sigurnost
# --------------------------------------------------------------------------

def min_separation_series(P):
    """Najmanja međusobna udaljenost u roju za svaki vremenski uzorak."""
    return np.array([pdist(p).min() for p in P])


# --------------------------------------------------------------------------
# Usporedba metoda dodjele
# --------------------------------------------------------------------------

def assignment_comparison(plan, methods=("hungarian", "greedy", "random")):
    """Za svaki prijelaz plana usporedi metode dodjele uz iste početne položaje."""
    rows = []
    for seg in plan.transitions:
        for m in methods:
            perm = assign(seg.p0, seg.formation.points, m)
            goal = seg.formation.points[perm]
            dmin, _, _, dists = pairwise_min_separation(seg.p0, goal)
            L = np.linalg.norm(goal - seg.p0, axis=1)
            T, _ = transition_duration(seg.p0, goal, plan.v_max, plan.a_max)
            rows.append(dict(
                prijelaz=seg.label,
                metoda=METHOD_NAMES[m],
                min_razmak_m=dmin,
                konfliktni_parovi=int((dists < plan.d_safe - 1e-9).sum()),
                ukupni_put_m=float(L.sum()),
                najdulji_put_m=float(L.max()),
                trajanje_s=T,
            ))
    return rows


# --------------------------------------------------------------------------
# Skalabilnost
# --------------------------------------------------------------------------

def scalability(ns, spacing, d_safe, v_max=3.0, a_max=1.5, repeats=3):
    """Vrijeme računanja i sigurnost za sve veći roj.

    Za svaki N mjere se dva prijelaza: tlo -> kugla i kugla -> ekran."""
    rows = []
    for n in ns:
        A = ground_grid(n, spacing).points
        B = sphere(n, spacing).points
        C = screen(n, spacing).points
        t_assign, t_check, t_greedy = [], [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            p1 = assign(A, B, "hungarian")
            p2 = assign(B, C, "hungarian")
            t1 = time.perf_counter()
            d1 = pairwise_min_separation(A, B[p1])[0]
            d2 = pairwise_min_separation(B, C[p2])[0]
            transition_duration(A, B[p1], v_max, a_max)
            transition_duration(B, C[p2], v_max, a_max)
            t2 = time.perf_counter()
            assign(A, B, "greedy")
            assign(B, C, "greedy")
            t3 = time.perf_counter()
            t_assign.append((t1 - t0) / 2)
            t_check.append((t2 - t1) / 2)
            t_greedy.append((t3 - t2) / 2)
        g1 = assign(A, B, "greedy")
        g2 = assign(B, C, "greedy")
        gd1, _, _, gdist1 = pairwise_min_separation(A, B[g1])
        gd2, _, _, gdist2 = pairwise_min_separation(B, C[g2])
        rows.append(dict(
            N=int(n),
            dodjela_madarski_ms=1000 * float(np.median(t_assign)),
            provjera_razmaka_ms=1000 * float(np.median(t_check)),
            dodjela_pohlepna_ms=1000 * float(np.median(t_greedy)),
            min_razmak_madarski_m=float(min(d1, d2)),
            min_razmak_pohlepna_m=float(min(gd1, gd2)),
            konflikti_pohlepna=int((gdist1 < d_safe).sum() + (gdist2 < d_safe).sum()),
        ))
    return rows


# --------------------------------------------------------------------------
# Zapis rezultata
# --------------------------------------------------------------------------

def write_csv(rows, path):
    """Spremi listu rječnika kao CSV (separator ';' i decimalni zarez -> Excel na hrvatskom)."""
    if not rows:
        return
    keys = list(rows[0].keys())

    def fmt(v):
        if isinstance(v, float):
            return f"{v:.4f}".replace(".", ",")
        return str(v)

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(";".join(keys) + "\n")
        for r in rows:
            f.write(";".join(fmt(r[k]) for k in keys) + "\n")


def format_table(rows, title):
    """Tablica kao čitljiv tekst."""
    if not rows:
        return f"{title}\n  (nema podataka)\n"
    keys = list(rows[0].keys())

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    cells = [[fmt(r[k]) for k in keys] for r in rows]
    w = [max(len(k), *(len(c[i]) for c in cells)) for i, k in enumerate(keys)]
    out = [title, "  " + "  ".join(k.ljust(w[i]) for i, k in enumerate(keys))]
    for c in cells:
        out.append("  " + "  ".join(c[i].ljust(w[i]) for i in range(len(keys))))
    return "\n".join(out) + "\n"


# ============================================================================
# SLIKE ZA RAD I ANIMACIJA (plots)
# ============================================================================
# Slike za diplomski rad i animacija predstave (matplotlib).
#
# Svaka funkcija sprema jednu sliku u PNG (200 dpi), spremnu za Word.
# Grafovi imaju bijelu pozadinu; prikazi predstave imaju tamnu ("noćnu") pozadinu
# jer boje točaka ondje prikazuju stvarne boje LED-ova.


# Boje grafova
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e0"
SHADE = "#f0efec"
LIMIT = "#d03b3b"          # granica sigurne udaljenosti
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Prikaz predstave
NIGHT = "#06070d"
NIGHT_TEXT = "#e6e6ea"
OFF = np.array([0.24, 0.24, 0.28])   # ugašen LED

EFFECT_SHORT = {
    "solid": "jednobojno", "gradient": "gradijent", "rainbow": "duga", "pulse": "pulsiranje",
    "wave": "val", "chase": "kruženje svjetla", "sparkle": "svjetlucanje",
}


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9.5, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": INK2, "axes.edgecolor": MUTED,
        "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "legend.frameon": False, "lines.linewidth": 1.6,
    })


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path


def _display_colors(col):
    """LED boje za prikaz: ugašeni (tamni) LED-ovi prikazuju se kao sivi."""
    col = np.clip(np.asarray(col, float), 0, 1)
    out = col.copy()
    dark = col.max(axis=1) < 0.06
    out[dark] = OFF
    return out, dark


def _shade_transitions(ax, plan):
    for s in plan.transitions:
        ax.axvspan(s.t0, s.t1, color=SHADE, zorder=0, lw=0)


def _hold_segments(plan):
    return [s for s in plan.segments if s.kind == "zadrzavanje" and s.formation is not plan.start]


def _equal_3d(ax, P, zoom=1.0):
    lo, hi = P.min(axis=0), P.max(axis=0)
    c = (lo + hi) / 2
    r = max((hi - lo).max() / 2, 1.0)
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    try:
        ax.set_box_aspect((1, 1, 1), zoom=zoom)
    except TypeError:                     # starije verzije matplotliba nemaju 'zoom'
        ax.set_box_aspect((1, 1, 1))


def _draw_swarm(ax, pos, col, core=10, glow=60):
    c, dark = _display_colors(col)
    ax.scatter(*pos[~dark].T, s=glow, c=c[~dark], alpha=0.22, depthshade=False, lw=0)
    ax.scatter(*pos.T, s=core, c=c, depthshade=False, lw=0)


# --------------------------------------------------------------------------
# Teorija
# --------------------------------------------------------------------------

def motion_profile(path):
    tau = np.linspace(0, 1, 400)
    s, ds, dds = min_jerk(tau)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), constrained_layout=True)
    data = [(s, "Položaj  s(τ)"), (ds, "Brzina  ds/dτ"), (dds, "Ubrzanje  d²s/dτ²")]
    for ax, (y, title) in zip(axs, data):
        ax.plot(tau, y, color=SERIES[0])
        ax.set_title(title)
        ax.set_xlabel("τ = (t − t₀) / T")
        ax.set_xlim(0, 1)
    axs[1].plot([0.5], [PEAK_VEL], "o", ms=4, color=INK)
    axs[1].text(0.5, PEAK_VEL + 0.08, f"max {PEAK_VEL:.3f}", ha="center", va="bottom", color=INK2)
    axs[1].set_ylim(-0.08, PEAK_VEL + 0.45)
    t_a = 0.5 - np.sqrt(3) / 6
    axs[2].plot([t_a, 1 - t_a], [PEAK_ACC, -PEAK_ACC], "o", ms=4, color=INK)
    axs[2].text(t_a, PEAK_ACC + 0.4, f"max {PEAK_ACC:.2f}", ha="center", va="bottom", color=INK2)
    axs[2].text(1 - t_a, -PEAK_ACC - 0.4, f"min −{PEAK_ACC:.2f}", ha="center", va="top", color=INK2)
    axs[2].set_ylim(-PEAK_ACC - 2.2, PEAK_ACC + 2.2)
    return _save(fig, path)


# --------------------------------------------------------------------------
# Formacije i svjetlosni uzorci
# --------------------------------------------------------------------------

def formations_gallery(plan, path):
    holds = _hold_segments(plan)
    cols = 4
    rows = int(np.ceil(len(holds) / cols))
    fig = plt.figure(figsize=(7.4, 1.95 * rows + 0.2), facecolor=NIGHT)
    for k, seg in enumerate(holds):
        ax = fig.add_subplot(rows, cols, k + 1, projection="3d")
        ax.set_facecolor(NIGHT)
        ax.set_axis_off()
        # trenutak u kojem uzorak najjače svijetli (npr. vrh pulsa)
        cand = seg.t0 + np.linspace(0.05, 0.95, 24) * seg.T
        t_best = max(cand, key=lambda t: plan.state(t).col.sum())
        st = plan.state(t_best)
        _draw_swarm(ax, st.pos, st.col, core=8, glow=45)
        _equal_3d(ax, st.pos)
        ax.view_init(elev=10, azim=-75)
        ax.set_title(f"{seg.label}\n{EFFECT_SHORT[seg.effect.kind]}", color=NIGHT_TEXT,
                     fontsize=8.5, pad=-2, loc="center")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.93, wspace=0, hspace=0.12)
    return _save(fig, path)


def light_patterns(plan, path):
    """Prostorno-vremenski uzorci: isti uzorak u četiri trenutka."""
    wanted = []
    for seg in _hold_segments(plan):
        if seg.effect.kind in ("wave", "chase", "pulse", "rainbow") and \
                seg.effect.kind not in [w.effect.kind for w in wanted]:
            wanted.append(seg)
    wanted = wanted[:3]
    if not wanted:
        return None
    nt = 4
    fig, axs = plt.subplots(len(wanted), nt, figsize=(7.4, 1.9 * len(wanted)),
                            facecolor=NIGHT, squeeze=False)
    for r, seg in enumerate(wanted):
        p = seg.effect.params
        period = {"wave": p.get("wavelength", 1) / max(p.get("speed", 1), 1e-9),
                  "chase": p.get("period", 1), "pulse": p.get("period", 1),
                  "rainbow": 1 / max(abs(p.get("speed", 0.25)), 1e-9)}[seg.effect.kind]
        for c in range(nt):
            ax = axs[r, c]
            ax.set_facecolor(NIGHT)
            ax.set_axis_off()
            t = c * period / nt
            col = seg.effect.colors(seg.formation, t)[seg.slots]
            dc, dark = _display_colors(col)
            ax.scatter(seg.p1[~dark, 0], seg.p1[~dark, 2], s=70, c=dc[~dark], alpha=0.25, lw=0)
            ax.scatter(seg.p1[:, 0], seg.p1[:, 2], s=12, c=dc, lw=0)
            ax.set_aspect("equal")
            ax.set_title(f"t = {t:.2f} s", color=NIGHT_TEXT, fontsize=8.5, loc="center")
        axs[r, 0].text(-0.08, 0.5, f"{seg.label}\n{EFFECT_SHORT[seg.effect.kind]}",
                       transform=axs[r, 0].transAxes, rotation=90, va="center", ha="center",
                       color=NIGHT_TEXT, fontsize=8.5)
    fig.subplots_adjust(left=0.05, right=1, bottom=0.02, top=0.92, wspace=0.05, hspace=0.25)
    return _save(fig, path)


# --------------------------------------------------------------------------
# Dodjela i sigurnost
# --------------------------------------------------------------------------

def assignment_paths(plan, path):
    """Putanje jednog prijelaza: mađarski algoritam vs. pohlepna dodjela."""
    best, best_conf = None, -1
    for seg in plan.transitions:
        pts = np.vstack([seg.p0, seg.formation.points])
        if np.ptp(pts[:, 1]) > 0.5:      # samo prijelazi u okomitoj ravnini x-z
            continue
        g = assign(seg.p0, seg.formation.points, "greedy")
        _, _, _, d = pairwise_min_separation(seg.p0, seg.formation.points[g])
        conf = int((d < plan.d_safe).sum())
        if conf > best_conf:
            best, best_conf = seg, conf
    if best is None:
        best = plan.transitions[min(1, len(plan.transitions) - 1)]
    seg = best

    allp = np.vstack([seg.p0, seg.formation.points])
    ratio = np.ptp(allp[:, 2]) / max(np.ptp(allp[:, 0]), 1e-9)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, min(6.0, max(2.8, 3.3 * ratio + 1.9))),
                            constrained_layout=True)
    n = plan.n
    iu, ju = np.triu_indices(n, 1)
    for ax, method, name in zip(axs, ("hungarian", "greedy"),
                                ("Mađarski algoritam", "Pohlepna dodjela")):
        perm = assign(seg.p0, seg.formation.points, method)
        goal = seg.formation.points[perm]
        dmin, _, _, d = pairwise_min_separation(seg.p0, goal)
        bad = d < plan.d_safe
        bad_drones = np.unique(np.concatenate([iu[bad], ju[bad]]))
        for i in range(n):
            red = i in bad_drones
            ax.plot([seg.p0[i, 0], goal[i, 0]], [seg.p0[i, 2], goal[i, 2]],
                    color=LIMIT if red else MUTED, lw=1.4 if red else 0.8, zorder=2 if red else 1)
        ax.scatter(seg.p0[:, 0], seg.p0[:, 2], s=16, facecolor="white", edgecolor=INK2,
                   lw=0.9, zorder=3)
        ax.scatter(goal[:, 0], goal[:, 2], s=16, color=SERIES[0], zorder=3)
        ax.set_title(f"{name}\nmin. razmak {dmin:.2f} m, konfliktnih parova: {int(bad.sum())}")
        ax.set_xlabel("x [m]")
    pad = 1.5
    for ax in axs:
        ax.set_xlim(allp[:, 0].min() - pad, allp[:, 0].max() + pad)
        ax.set_ylim(allp[:, 2].min() - pad, allp[:, 2].max() + pad)
        ax.set_aspect("equal", adjustable="box")
    axs[0].set_ylabel("z [m]")
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="početni položaj"),
               Line2D([], [], marker="o", ls="", color=SERIES[0], label="ciljni položaj"),
               Line2D([], [], color=MUTED, lw=0.8, label="putanja"),
               Line2D([], [], color=LIMIT, lw=1.4,
                      label=f"dron u paru bližem od {plan.d_safe:.1f} m")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Prijelaz {seg.label}", x=0.01, ha="left", fontweight="bold", fontsize=10)
    return _save(fig, path)


def min_distance(plan, series, path):
    """series: lista (naziv, times, P)."""
    fig, ax = plt.subplots(figsize=(7.2, 2.9), constrained_layout=True)
    _shade_transitions(ax, plan)
    top = plan.d_safe
    for k, (name, times, P) in enumerate(series):
        ms = min_separation_series(P)
        top = max(top, ms.max())
        ax.plot(times, ms, color=SERIES[k], lw=1.6 if k == 0 else 1.1, label=name)
    ax.axhline(plan.d_safe, color=LIMIT, lw=1.2, ls="--")
    ax.text(plan.duration, plan.d_safe, f" d_sig = {plan.d_safe:.1f} m", color=LIMIT,
            va="center", ha="left", fontsize=8.5)
    if plan.d_plan > plan.d_safe:
        ax.axhline(plan.d_plan, color=INK2, lw=0.9, ls=":")
        ax.text(plan.duration, plan.d_plan, f" d_sig + 2e = {plan.d_plan:.1f} m", color=INK2,
                va="center", ha="left", fontsize=8.5)
    ax.set_ylim(0, top * 1.15)
    ax.set_xlim(0, plan.duration)
    ax.set_xlabel("Vrijeme [s]")
    ax.set_ylabel("Najmanja udaljenost [m]")
    ax.set_title("Najmanja međusobna udaljenost dronova")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor=SHADE, edgecolor=MUTED, lw=0.5, label="prijelaz"))
    ax.legend(handles=handles, loc="lower left", ncol=3)
    return _save(fig, path)


def plot_assignment_comparison(rows, d_safe, path):
    labels = list(dict.fromkeys(r["prijelaz"] for r in rows))
    methods = list(dict.fromkeys(r["metoda"] for r in rows))
    x = np.arange(len(labels))
    w = 0.8 / len(methods)
    fig, axs = plt.subplots(2, 1, figsize=(7.4, 5.0), constrained_layout=True, sharex=True)
    for k, m in enumerate(methods):
        dmin = [next(r["min_razmak_m"] for r in rows if r["prijelaz"] == lab and r["metoda"] == m)
                for lab in labels]
        conf = [next(r["konfliktni_parovi"] for r in rows if r["prijelaz"] == lab and r["metoda"] == m)
                for lab in labels]
        off = (k - (len(methods) - 1) / 2) * w
        axs[0].bar(x + off, dmin, w * 0.9, color=SERIES[k], label=m, zorder=2)
        axs[1].bar(x + off, conf, w * 0.9, color=SERIES[k], label=m, zorder=2)
    axs[0].axhline(d_safe, color=LIMIT, ls="--", lw=1.2, zorder=3)
    axs[0].set_ylabel("Najmanja udaljenost [m]")
    axs[0].set_title("Najmanja udaljenost tijekom prijelaza")
    axs[1].set_ylabel("Broj parova")
    axs[1].set_title(f"Broj parova dronova bližih od {d_safe:.1f} m")
    handles, lab = axs[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=LIMIT, ls="--", lw=1.2))
    lab.append(f"sigurna udaljenost {d_safe:.1f} m")
    fig.legend(handles, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(labels, rotation=25, ha="right")
    for ax in axs:
        ax.grid(axis="x", visible=False)
    return _save(fig, path)


# --------------------------------------------------------------------------
# Točnost i sinkronizacija
# --------------------------------------------------------------------------

def tracking_error(plan, times, P, path, title="Pogreška praćenja putanje"):
    ref = np.array([plan.state(t).pos for t in times])
    err = np.linalg.norm(P - ref, axis=2)
    fig, ax = plt.subplots(figsize=(7.2, 2.8), constrained_layout=True)
    _shade_transitions(ax, plan)
    ax.plot(times, err.max(axis=1), color=SERIES[1], lw=1.1, label="najveća (među dronovima)")
    ax.plot(times, np.sqrt((err ** 2).mean(axis=1)), color=SERIES[0], label="RMS (svi dronovi)")
    ax.set_xlim(0, plan.duration)
    ax.set_ylim(0, 1.35 * max(float(err.max()), 1e-3))
    ax.set_xlabel("Vrijeme [s]")
    ax.set_ylabel("Pogreška položaja [m]")
    ax.set_title(title)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor=SHADE, edgecolor=MUTED, lw=0.5, label="prijelaz"))
    ax.legend(handles=handles, loc="upper right", ncol=3)
    return _save(fig, path)


def sync_strip(rows, lags_all, path):
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.0), constrained_layout=True)
    rng = np.random.default_rng(0)
    for k, (r, lags) in enumerate(zip(rows, lags_all)):
        y = k + rng.uniform(-0.18, 0.18, len(lags))
        ax.scatter(lags * 1000, y, s=14, color=SERIES[0], alpha=0.75, lw=0, zorder=2)
        if len(lags):
            ax.text(1.01, k, f"raspon {1000 * (lags.max() - lags.min()):.0f} ms",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=1.0, zorder=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["prijelaz"] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Kašnjenje za planom na polovici puta [ms]   (0 = točno po planu)")
    ax.set_title("Vremenska sinkronizacija: svaka točka je jedan dron")
    return _save(fig, path)


def light_motion_sync(plan, times, P, path, n_show=4):
    """Pokazuje da se boja mijenja istodobno s gibanjem."""
    best, score = None, -1.0
    for seg in plan.transitions[:-1]:
        s = float(np.abs(seg.c1 - seg.c0).sum(axis=1).mean())
        if s > score:
            best, score = seg, s
    seg = best
    L = np.linalg.norm(seg.p1 - seg.p0, axis=1)
    drones = np.argsort(-L)[:n_show]
    pad = min(2.0, 0.25 * seg.T)
    mask = (times >= seg.t0 - pad) & (times <= seg.t1 + pad)
    tt = times[mask]
    delta = seg.p1 - seg.p0
    lam = np.einsum("kij,ij->ki", P[mask][:, drones] - seg.p0[drones], delta[drones]) / \
        np.einsum("ij,ij->i", delta[drones], delta[drones])
    tp = np.linspace(tt[0], tt[-1], 400)
    s_plan = min_jerk((tp - seg.t0) / seg.T)[0]
    cols = np.array([plan.state(t).col[drones] for t in tp])        # (K, n_show, 3)

    fig, axs = plt.subplots(2, 1, figsize=(7.2, 3.9), constrained_layout=True, sharex=True,
                            gridspec_kw=dict(height_ratios=[2.2, 1]))
    for k, i in enumerate(drones):
        axs[0].plot(tt, lam[:, k], color=SERIES[k], lw=1.2, label=f"dron {i}")
    axs[0].plot(tp, s_plan, color=INK, ls="--", lw=1.2, label="plan: s(t) = udio puta = udio promjene boje")
    axs[0].set_ylabel("Udio prijeđenog puta")
    axs[0].set_title(f"Gibanje i svjetlo tijekom prijelaza {seg.label}")
    axs[0].legend(loc="lower right", fontsize=8)
    img = np.transpose(cols, (1, 0, 2))
    axs[1].imshow(img, aspect="auto", extent=(tp[0], tp[-1], n_show - 0.5, -0.5),
                  interpolation="nearest")
    axs[1].set_yticks(range(n_show))
    axs[1].set_yticklabels([f"dron {i}" for i in drones])
    axs[1].grid(False)
    axs[1].set_xlabel("Vrijeme [s]")
    axs[1].set_title("Boja LED-a", fontsize=9.5)
    for ax in axs:
        for t in (seg.t0, seg.t1):
            ax.axvline(t, color=INK2, lw=0.9, ls=":")
    axs[0].text(seg.t0, 1.04, " početak", color=INK2, fontsize=8, va="bottom")
    axs[0].text(seg.t1, 1.04, " kraj", color=INK2, fontsize=8, va="bottom")
    return _save(fig, path)


# --------------------------------------------------------------------------
# Skalabilnost
# --------------------------------------------------------------------------

def plot_scalability(rows, d_safe, path):
    N = np.array([r["N"] for r in rows])
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), constrained_layout=True)
    ax = axs[0]
    for k, (key, name) in enumerate([("dodjela_madarski_ms", "dodjela (mađarski)"),
                                     ("provjera_razmaka_ms", "provjera razmaka"),
                                     ("dodjela_pohlepna_ms", "dodjela (pohlepna)")]):
        ax.plot(N, [max(r[key], 1e-3) for r in rows], marker="o", ms=4, color=SERIES[k], label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Broj dronova N")
    ax.set_ylabel("Vrijeme računanja [ms]")
    ax.set_title("Vrijeme računanja jednog prijelaza")
    ax.legend(loc="upper left", fontsize=8)
    ax = axs[1]
    ax.plot(N, [r["min_razmak_madarski_m"] for r in rows], marker="o", ms=4, color=SERIES[0],
            label="mađarski algoritam")
    ax.plot(N, [r["min_razmak_pohlepna_m"] for r in rows], marker="o", ms=4, color=SERIES[2],
            label="pohlepna dodjela")
    ax.axhline(d_safe, color=LIMIT, ls="--", lw=1.2)
    ax.text(N[0], d_safe, f"d_sig = {d_safe:.1f} m", color=LIMIT, va="bottom", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_ylim(0, None)
    ax.set_xlabel("Broj dronova N")
    ax.set_ylabel("Najmanja udaljenost [m]")
    ax.set_title("Sigurnost s porastom roja")
    ax.legend(loc="center right", fontsize=8)
    return _save(fig, path)


# --------------------------------------------------------------------------
# Animacija
# --------------------------------------------------------------------------

def render_animation(plan, times, P, path, fps=20, speed=2.5, dpi=100, progress=None):
    """Animacija predstave. Ako ffmpeg nije dostupan, sprema GIF (rjeđe sličice).

    Vraća stvarnu putanju spremljene datoteke."""
    use_mp4 = path.lower().endswith(".mp4") and animation.FFMpegWriter.isAvailable()
    if not use_mp4:
        path = path.rsplit(".", 1)[0] + ".gif"
        fps, speed, dpi = 10, max(speed, 4.0), 70
    frame_t = np.arange(0.0, plan.duration, speed / fps)

    fig = plt.figure(figsize=(7.2, 4.5), facecolor=NIGHT)
    ax = fig.add_axes([0, 0, 1, 0.93], projection="3d")
    ax.set_facecolor(NIGHT)
    ax.set_axis_off()
    allp = P.reshape(-1, 3)
    _equal_3d(ax, allp, zoom=1.45)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    gx = np.linspace(lo[0], hi[0], 9)
    gy = np.linspace(lo[1] - 2, hi[1] + 2, 9)
    for x in gx:
        ax.plot([x, x], [gy[0], gy[-1]], [0, 0], color="#1c1f2b", lw=0.6)
    for y in gy:
        ax.plot([gx[0], gx[-1]], [y, y], [0, 0], color="#1c1f2b", lw=0.6)
    st = plan.state(0.0)
    glow = ax.scatter(*st.pos.T, s=110, depthshade=False, lw=0)
    core = ax.scatter(*st.pos.T, s=14, depthshade=False, lw=0)
    title = fig.text(0.02, 0.95, "", color=NIGHT_TEXT, fontsize=10, family="monospace")

    def update(f):
        t = frame_t[f]
        k = min(int(np.searchsorted(times, t)), len(times) - 1)
        pos = P[k]
        state = plan.state(t)
        c, dark = _display_colors(state.col)
        ga = np.column_stack([c, np.where(dark, 0.0, 0.22)])
        core._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
        core.set_facecolor(c)
        core.set_edgecolor(c)
        glow._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
        glow.set_facecolor(ga)
        glow.set_edgecolor(ga)
        ax.view_init(elev=10 + 6 * np.sin(2 * np.pi * f / max(len(frame_t), 1)),
                     azim=-80 + 25 * np.sin(2 * np.pi * f / max(len(frame_t), 1)))
        title.set_text(f"t = {t:5.1f} s   {plan.segments[state.segment].label}")
        if progress and f % 50 == 0:
            progress(f, len(frame_t))
        return core, glow, title

    anim = animation.FuncAnimation(fig, update, frames=len(frame_t), blit=False)
    if use_mp4:
        writer = animation.FFMpegWriter(fps=fps, bitrate=3000, codec="libx264",
                                        extra_args=["-pix_fmt", "yuv420p", "-preset", "veryfast"])
    else:
        writer = animation.PillowWriter(fps=fps)
    anim.save(path, writer=writer, dpi=dpi, savefig_kwargs={"facecolor": NIGHT})
    plt.close(fig)
    return path
