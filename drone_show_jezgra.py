"""
drone_show_jezgra.py - jezgra sustava za sinkronizirano formiranje svjetlosnih
efekata roja dronova (diplomski rad, FSB Zagreb, 2026.).

Datoteka objedinjuje sve dijelove paketa drone_show koji ne ovise o ROS-u ni o
matplotlibu (rade i na Windowsima):

    formations  - formacije (prostorni uzorci)
    assignment  - dodjela dronova točkama formacije
    trajectory  - vremenski usklađeni prijelazi i provjera sigurnog razmaka
    lights      - svjetlosni efekti (prostorni i vremenski uzorci)
    show        - plan cijele predstave (ShowPlan, state(t))
    shows       - definicije predstava ('test', 'demo'), build_show
    control     - zakon upravljanja regulatora roja u Gazebu
    world_gen   - generator Gazebo (SDF) svijeta s N dronova

Pokretanje datoteke kao skripte zapisuje Gazebo svijet:
    python3 drone_show_jezgra.py --n 25 --out drone_show.sdf
"""


from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist

__version__ = "1.0.0"


# ============================================================================
# FORMACIJE (formations)
# ============================================================================
# Formacije (prostorni uzorci) za svjetlosnu predstavu dronova.
#
# Koordinatni sustav (desni):
#     x - vodoravno, lijevo-desno gledano od publike
#     y - dubina; publika stoji na y < 0 i gleda prema +y
#     z - visina
# Dvodimenzionalni uzorci (krug, srce, zvijezda, ekran, tekst) leže u okomitoj
# ravnini x-z, okrenutoj prema publici.
#
# Svaka formacija ima točno N točaka (jedna točka = jedan dron). Ako uzorak
# treba manje dronova nego što ih ima u roju (npr. tekst), višak dronova ide na
# rezervne pozicije iza uzorka i ima ugašeno svjetlo (active = False).
#
# Svaki uzorak se skalira tako da je najmanji razmak između dviju točaka točno
# `spacing`. Time je uvjet sigurnog razmaka (vidi trajectory.py) ispunjen za
# svaku formaciju, a veličina uzorka raste s brojem dronova.


# Visina donjeg ruba uzoraka u zraku [m]
DEFAULT_ALTITUDE = 6.0
# Visina dronova na tlu, prije polijetanja i nakon slijetanja [m]
GROUND_ALTITUDE = 0.15


@dataclass
class Formation:
    """Jedna formacija: N ciljnih točaka i oznaka koje točke svijetle."""
    name: str
    points: np.ndarray   # (N, 3) koordinate točaka [m]
    active: np.ndarray   # (N,) True = točka je dio uzorka (svjetlo upaljeno)

    @property
    def n(self) -> int:
        return len(self.points)

    def min_spacing(self) -> float:
        """Najmanja udaljenost između bilo koje dvije točke formacije [m]."""
        if self.n < 2:
            return float("inf")
        return float(pdist(self.points).min())


# --------------------------------------------------------------------------
# Pomoćne funkcije
# --------------------------------------------------------------------------

def _xz(u, v):
    """2D uzorak (u, v) -> točke u okomitoj ravnini x-z (y = 0)."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    return np.column_stack([u, np.zeros_like(u), v])


def _resample(curve, n, closed=True):
    """Uzima n točaka jednoliko raspoređenih po duljini krivulje.

    Krivulja je zadana gustim nizom točaka (izlomljena linija)."""
    pts = np.asarray(curve, float)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, s[-1], n, endpoint=not closed)
    out = np.empty((n, pts.shape[1]))
    for k in range(pts.shape[1]):
        out[:, k] = np.interp(targets, s, pts[:, k])
    return out


def _spread_on_curve(curve, n, closed=True, dense=2500, iters=30):
    """Bira n točaka na krivulji tako da im je NAJMANJA euklidska udaljenost
    što veća.

    Jednoliko uzorkovanje po duljini luka ne valja kod oštrih vrhova (vrh srca,
    krakovi zvijezde): dvije točke s obje strane vrha budu preblizu, pa se cijeli
    uzorak mora jako povećati da bi zadovoljio sigurni razmak. Ovdje se hoda po
    krivulji i prihvaća sljedeća točka tek kad je od SVIH dosad prihvaćenih
    udaljena barem r; razmak r traži se bisekcijom (najveći r za koji stane n točaka).
    """
    dense = max(dense, 12 * n)
    pts = _resample(curve, dense, closed=closed)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = seg.sum() + (np.linalg.norm(pts[-1] - pts[0]) if closed else 0.0)

    def walk(r):
        chosen = [0]
        for m in range(1, dense):
            if np.min(np.linalg.norm(pts[chosen] - pts[m], axis=1)) >= r:
                chosen.append(m)
        return chosen

    lo, hi = 0.0, total / (n if closed else max(n - 1, 1))
    best = walk(lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        chosen = walk(mid)
        if len(chosen) >= n:
            lo, best = mid, chosen
        else:
            hi = mid
    return pts[best[:n]]


def _fit(points, spacing, altitude):
    """Skalira uzorak tako da je najmanji razmak točno `spacing`, centrira ga
    iznad ishodišta (x, y) i podiže mu donji rub na visinu `altitude`."""
    p = np.array(points, float)
    if len(p) > 1:
        d = pdist(p).min()
        if d <= 1e-9:
            raise ValueError("Uzorak sadrži dvije iste točke.")
        p *= spacing / d
    center = (p.max(axis=0) + p.min(axis=0)) / 2.0
    p[:, 0] -= center[0]
    p[:, 1] -= center[1]
    p[:, 2] += altitude - p[:, 2].min()
    return p


def _with_reserve(pattern, n, spacing, altitude):
    """Ako uzorak ima manje od n točaka, ostatak dronova smješta na rezervne
    pozicije (ugašeno svjetlo) dva razmaka iza uzorka."""
    k = len(pattern)
    if k >= n:
        return pattern[:n], np.ones(n, bool)
    m = n - k
    cols = min(m, int(np.ceil(np.sqrt(2 * m))))
    idx = np.arange(m)
    x = (idx % cols - (cols - 1) / 2.0) * spacing
    z = altitude + (idx // cols) * spacing
    y = np.full(m, pattern[:, 1].max() + 2.0 * spacing)
    points = np.vstack([pattern, np.column_stack([x, y, z])])
    active = np.concatenate([np.ones(k, bool), np.zeros(m, bool)])
    return points, active


def _farthest_point_sample(p, n):
    """Iz skupa točaka bira n točaka koje su što ravnomjernije raspoređene."""
    chosen = [0]
    d = np.linalg.norm(p - p[0], axis=1)
    for _ in range(n - 1):
        k = int(np.argmax(d))
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(p - p[k], axis=1))
    return p[np.sort(chosen)]


# --------------------------------------------------------------------------
# Formacije
# --------------------------------------------------------------------------

def ground_grid(n, spacing, altitude=GROUND_ALTITUDE):
    """Pravokutna mreža na tlu (vodoravna ravnina x-y): polijetanje i slijetanje."""
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    idx = np.arange(n)
    x = (idx % cols - (cols - 1) / 2.0) * spacing
    y = (idx // cols - (rows - 1) / 2.0) * spacing
    pts = np.column_stack([x, y, np.full(n, altitude)])
    return Formation("Tlo", pts, np.ones(n, bool))


def circle(n, spacing, altitude=DEFAULT_ALTITUDE):
    """Okomiti krug okrenut prema publici. Točke idu u smjeru kazaljke na satu
    počevši od vrha (bitno za efekt 'chase')."""
    th = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    pts = _fit(_xz(np.cos(th), np.sin(th)), spacing, altitude)
    return Formation("Krug", pts, np.ones(n, bool))


def heart(n, spacing, altitude=DEFAULT_ALTITUDE):
    """Srce (klasična parametarska krivulja)."""
    t = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    u = 16 * np.sin(t) ** 3
    v = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    pts = _fit(_spread_on_curve(_xz(u, v), n), spacing, altitude)
    return Formation("Srce", pts, np.ones(n, bool))


def star(n, spacing, altitude=DEFAULT_ALTITUDE, tips=5, inner=0.42):
    """Zvijezda s `tips` krakova (obris)."""
    j = np.arange(2 * tips)
    r = np.where(j % 2 == 0, 1.0, inner)
    ang = np.pi / 2 - j * np.pi / tips
    pts = _fit(_spread_on_curve(_xz(r * np.cos(ang), r * np.sin(ang)), n), spacing, altitude)
    return Formation("Zvijezda", pts, np.ones(n, bool))


def sphere(n, spacing, altitude=DEFAULT_ALTITUDE):
    """Kugla (3D) - točke ravnomjerno po površini (Fibonaccijeva spirala)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + np.sqrt(5)) * i
    p = np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])
    return Formation("Kugla", _fit(p, spacing, altitude), np.ones(n, bool))


def helix(n, spacing, altitude=DEFAULT_ALTITUDE, turns=2.5, pitch=0.9):
    """Zavojnica (3D spirala) oko okomite osi."""
    t = np.linspace(0, 2 * np.pi * turns, 4000)
    p = np.column_stack([np.cos(t), np.sin(t), t / (2 * np.pi) * pitch])
    return Formation("Zavojnica", _fit(_spread_on_curve(p, n, closed=False), spacing, altitude),
                     np.ones(n, bool))


def screen(n, spacing, altitude=DEFAULT_ALTITUDE, aspect=16 / 9):
    """Okomita mreža ('ekran') - pogodna za prostorno-vremenske uzorke (val)."""
    cols = max(1, int(np.ceil(np.sqrt(n * aspect))))
    rows = int(np.ceil(n / cols))
    u, v = [], []
    left = n
    for r in range(rows):
        k = min(cols, left)
        u.extend(np.arange(k) - (k - 1) / 2.0)   # zadnji (nepotpun) red je centriran
        v.extend([rows - 1 - r] * k)
        left -= k
    pts = _fit(_xz(u, v), spacing, altitude)
    return Formation("Ekran", pts, np.ones(n, bool))


# 5x7 font ('#' = svijetli dron). Redovi odozgo prema dolje.
_FONT = {
    "A": ".###.|#...#|#...#|#####|#...#|#...#|#...#",
    "B": "####.|#...#|#...#|####.|#...#|#...#|####.",
    "C": ".###.|#...#|#....|#....|#....|#...#|.###.",
    "D": "####.|#...#|#...#|#...#|#...#|#...#|####.",
    "E": "#####|#....|#....|####.|#....|#....|#####",
    "F": "#####|#....|#....|####.|#....|#....|#....",
    "G": ".###.|#...#|#....|#.###|#...#|#...#|.####",
    "H": "#...#|#...#|#...#|#####|#...#|#...#|#...#",
    "I": ".###.|..#..|..#..|..#..|..#..|..#..|.###.",
    "J": "..###|...#.|...#.|...#.|...#.|#..#.|.##..",
    "K": "#...#|#..#.|#.#..|##...|#.#..|#..#.|#...#",
    "L": "#....|#....|#....|#....|#....|#....|#####",
    "M": "#...#|##.##|#.#.#|#.#.#|#...#|#...#|#...#",
    "N": "#...#|#...#|##..#|#.#.#|#..##|#...#|#...#",
    "O": ".###.|#...#|#...#|#...#|#...#|#...#|.###.",
    "P": "####.|#...#|#...#|####.|#....|#....|#....",
    "Q": ".###.|#...#|#...#|#...#|#.#.#|#..#.|.##.#",
    "R": "####.|#...#|#...#|####.|#.#..|#..#.|#...#",
    "S": ".####|#....|#....|.###.|....#|....#|####.",
    "T": "#####|..#..|..#..|..#..|..#..|..#..|..#..",
    "U": "#...#|#...#|#...#|#...#|#...#|#...#|.###.",
    "V": "#...#|#...#|#...#|#...#|#...#|.#.#.|..#..",
    "W": "#...#|#...#|#...#|#.#.#|#.#.#|#.#.#|.#.#.",
    "X": "#...#|#...#|.#.#.|..#..|.#.#.|#...#|#...#",
    "Y": "#...#|#...#|.#.#.|..#..|..#..|..#..|..#..",
    "Z": "#####|....#|...#.|..#..|.#...|#....|#####",
    "0": ".###.|#...#|#..##|#.#.#|##..#|#...#|.###.",
    "1": "..#..|.##..|..#..|..#..|..#..|..#..|.###.",
    "2": ".###.|#...#|....#|...#.|..#..|.#...|#####",
    "3": "####.|....#|....#|.###.|....#|....#|####.",
    "4": "...#.|..##.|.#.#.|#..#.|#####|...#.|...#.",
    "5": "#####|#....|####.|....#|....#|#...#|.###.",
    "6": ".###.|#....|#....|####.|#...#|#...#|.###.",
    "7": "#####|....#|...#.|..#..|.#...|.#...|.#...",
    "8": ".###.|#...#|#...#|.###.|#...#|#...#|.###.",
    "9": ".###.|#...#|#...#|.####|....#|....#|.###.",
    "-": ".....|.....|.....|.###.|.....|.....|.....",
    " ": ".....|.....|.....|.....|.....|.....|.....",
}


# Manji 3x5 font za kad roj nema dovoljno dronova za 5x7 (npr. 'FSB' = 25 točaka).
_FONT_SMALL = {
    "A": ".#.|#.#|###|#.#|#.#", "B": "##.|#.#|##.|#.#|##.", "C": ".##|#..|#..|#..|.##",
    "D": "##.|#.#|#.#|#.#|##.", "E": "###|#..|##.|#..|###", "F": "###|#..|##.|#..|#..",
    "G": ".##|#..|#.#|#.#|.##", "H": "#.#|#.#|###|#.#|#.#", "I": "###|.#.|.#.|.#.|###",
    "J": "..#|..#|..#|#.#|.#.", "K": "#.#|#.#|##.|#.#|#.#", "L": "#..|#..|#..|#..|###",
    "M": "#.#|###|###|#.#|#.#", "N": "###|#.#|#.#|#.#|#.#", "O": ".#.|#.#|#.#|#.#|.#.",
    "P": "##.|#.#|##.|#..|#..", "Q": ".#.|#.#|#.#|##.|.##", "R": "##.|#.#|##.|#.#|#.#",
    "S": ".##|#..|.#.|..#|##.", "T": "###|.#.|.#.|.#.|.#.", "U": "#.#|#.#|#.#|#.#|###",
    "V": "#.#|#.#|#.#|#.#|.#.", "W": "#.#|#.#|###|###|#.#", "X": "#.#|#.#|.#.|#.#|#.#",
    "Y": "#.#|#.#|.#.|.#.|.#.", "Z": "###|..#|.#.|#..|###", "0": "###|#.#|#.#|#.#|###",
    "1": ".#.|##.|.#.|.#.|###", "2": "##.|..#|.#.|#..|###", "3": "##.|..#|.#.|..#|##.",
    "4": "#.#|#.#|###|..#|..#", "5": "###|#..|##.|..#|##.", "6": ".##|#..|###|#.#|###",
    "7": "###|..#|.#.|.#.|.#.", "8": "###|#.#|###|#.#|###", "9": "###|#.#|###|..#|##.",
    "-": "...|...|###|...|...", " ": "...|...|...|...|...",
}


def text_dots(text, small=False):
    """Točke teksta u jedinicama mreže fonta (u desno, v gore)."""
    font = _FONT_SMALL if small else _FONT
    width = 4 if small else 6
    u, v = [], []
    for ci, ch in enumerate(text.upper()):
        rows = font.get(ch)
        if rows is None:
            raise ValueError(f"Znak '{ch}' nije podržan u fontu.")
        rows = rows.split("|")
        for r, line in enumerate(rows):
            for c, cell in enumerate(line):
                if cell == "#":
                    u.append(ci * width + c)
                    v.append(len(rows) - 1 - r)
    return _xz(u, v)


def text(n, spacing, altitude=DEFAULT_ALTITUDE, content="FSB"):
    """Tekst. Koristi se font 5x7 ako ima dovoljno dronova, inače manji 3x5.
    Ako ni on ne stane, uzima se ravnomjeran podskup točaka; ako tekst ima
    manje točaka od broja dronova, višak dronova ide u rezervu (ugašeni)."""
    dots = text_dots(content)
    if len(dots) > n:
        dots = text_dots(content, small=True)
    if len(dots) > n:
        dots = _farthest_point_sample(dots, n)
    pattern = _fit(dots, spacing, altitude)
    pts, active = _with_reserve(pattern, n, spacing, altitude)
    return Formation(f"Tekst '{content}'", pts, active)


FORMATIONS = {
    "krug": circle,
    "srce": heart,
    "zvijezda": star,
    "kugla": sphere,
    "zavojnica": helix,
    "ekran": screen,
    "tekst": text,
}


def make(kind, n, spacing, altitude=DEFAULT_ALTITUDE, **kwargs):
    """Stvara formaciju po imenu, npr. make('srce', 25, 2.2)."""
    if kind not in FORMATIONS:
        raise ValueError(f"Nepoznata formacija '{kind}'. Dostupne: {', '.join(FORMATIONS)}")
    return FORMATIONS[kind](n, spacing, altitude, **kwargs)


# ============================================================================
# DODJELA DRONOVA CILJNIM TOČKAMA (assignment)
# ============================================================================
# Dodjela dronova ciljnim točkama formacije.
#
# Problem dodjele: N dronova treba rasporediti na N ciljnih točaka tako da svaki
# dron dobije točno jednu točku. Rezultat je permutacija `perm`, gdje je
# perm[i] indeks ciljne točke za dron i.
#
# Glavna metoda je mađarski algoritam s cijenom jednakom KVADRATU udaljenosti.
# Uz pravocrtne i vremenski usklađene putanje (svi dronovi kreću i stižu
# istovremeno, vidi trajectory.py) takva dodjela jamči da dva drona nikad
# nisu bliže od  d_min / sqrt(2),  gdje je d_min najmanji razmak u početnoj i
# ciljnoj formaciji [Turpin, Michael, Kumar: CAPT, IJRR 2014].
#
# Pohlepna i slučajna dodjela služe samo za usporedbu u poglavlju s rezultatima.


def assign_hungarian(starts, goals):
    """Optimalna dodjela uz najmanji zbroj kvadrata udaljenosti.

    Isti problem rješava mađarski algoritam; SciPyjeva funkcija linear_sum_assignment
    koristi modificirani Jonker-Volgenantov algoritam, koji daje isto optimalno rješenje."""
    cost = cdist(starts, goals, "sqeuclidean")
    rows, cols = linear_sum_assignment(cost)
    perm = np.empty(len(starts), dtype=int)
    perm[rows] = cols
    return perm


def assign_greedy(starts, goals):
    """Pohlepna dodjela: redom spaja najbliži još slobodan par dron-točka."""
    cost = cdist(starts, goals, "sqeuclidean")
    n, m = cost.shape
    perm = -np.ones(n, dtype=int)
    used = np.zeros(m, dtype=bool)
    done = 0
    for flat in np.argsort(cost, axis=None, kind="stable"):
        i, j = divmod(int(flat), m)
        if perm[i] < 0 and not used[j]:
            perm[i] = j
            used[j] = True
            done += 1
            if done == n:
                break
    return perm


def assign_random(starts, goals, seed=0):
    """Slučajna dodjela (donja granica kvalitete)."""
    return np.random.default_rng(seed).permutation(len(starts))


METHODS = {
    "hungarian": assign_hungarian,
    "greedy": assign_greedy,
    "random": assign_random,
}

METHOD_NAMES = {
    "hungarian": "Mađarski algoritam",
    "greedy": "Pohlepna dodjela",
    "random": "Slučajna dodjela",
}


def assign(starts, goals, method="hungarian"):
    """Dodjela odabranom metodom ('hungarian', 'greedy' ili 'random')."""
    if method not in METHODS:
        raise ValueError(f"Nepoznata metoda dodjele '{method}'.")
    starts = np.asarray(starts, float)
    goals = np.asarray(goals, float)
    if len(starts) != len(goals):
        raise ValueError("Broj dronova i broj ciljnih točaka moraju biti jednaki.")
    return METHODS[method](starts, goals)


# ============================================================================
# VREMENSKI USKLAĐENI PRIJELAZI (trajectory)
# ============================================================================
# Vremenski usklađeni prijelazi između formacija.
#
# Svaki dron leti PRAVOCRTNO od početne do ciljne točke:
#
#     p_i(t) = p_i0 + s(tau) * (g_i - p_i0),    tau = (t - t0) / T
#
# gdje je s(tau) ZAJEDNIČKI normirani profil gibanja za sve dronove. Zbog toga:
#   * svi dronovi kreću i stižu u istom trenutku (vremenska sinkronizacija),
#   * svaki dron prijeđe isti udio svog puta u istom trenutku.
#
# Za s(tau) koristi se polinom 5. reda minimalnog trzaja (minimum jerk):
#
#     s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5
#
# koji ima nultu brzinu i ubrzanje na početku i kraju prijelaza (glatko
# kretanje i zaustavljanje). Najveće vrijednosti derivacija su
#     max s'  = 1.875        (u tau = 0.5)
#     max s'' = 10/sqrt(3)   (u tau = 0.5 -+ sqrt(3)/6)
# pa se trajanje prijelaza T bira tako da najdalji dron ne prekorači zadanu
# najveću brzinu v_max i ubrzanje a_max.


PEAK_VEL = 1.875                 # max s'(tau)
PEAK_ACC = 10.0 / np.sqrt(3.0)   # max |s''(tau)|


def min_jerk(tau):
    """Profil minimalnog trzaja: vraća s, ds/dtau, d2s/dtau2."""
    tau = np.clip(tau, 0.0, 1.0)
    t2 = tau * tau
    t3 = t2 * tau
    s = 10 * t3 - 15 * t3 * tau + 6 * t3 * t2
    ds = 30 * t2 - 60 * t3 + 30 * t3 * tau
    dds = 60 * tau - 180 * t2 + 120 * t3
    return s, ds, dds


def transition_duration(starts, goals, v_max, a_max, t_min=2.0, rounding=0.5):
    """Trajanje prijelaza T [s] i najdulji put L_max [m].

    T = max(1.875 L/v_max, sqrt(5.77 L/a_max), t_min), zaokruženo naviše."""
    lengths = np.linalg.norm(np.asarray(goals) - np.asarray(starts), axis=1)
    L = float(lengths.max()) if len(lengths) else 0.0
    T = max(PEAK_VEL * L / v_max, np.sqrt(PEAK_ACC * L / a_max), t_min)
    T = float(np.ceil(T / rounding - 1e-9) * rounding)
    return T, L


def pairwise_min_separation(starts, goals):
    """TOČNA najmanja međusobna udaljenost svih parova dronova tijekom prijelaza.

    Budući da svi dronovi dijele isti profil s(tau) koji monotono raste od 0 do 1,
    relativni položaj para (i, j) je
        r(s) = a + s*d,   a = p_i0 - p_j0,   d = (g_i - g_j) - a,   s u [0, 1]
    tj. dužina u prostoru. Najmanja udaljenost para je udaljenost ishodišta od
    te dužine, što se računa analitički (bez uzorkovanja u vremenu).

    Vraća:
        d_min  - najmanja udaljenost u cijelom roju [m]
        pair   - par dronova (i, j) kod kojeg se javlja
        s_min  - vrijednost profila s u kojoj se javlja (0 = početak, 1 = kraj)
        dists  - najmanje udaljenosti svih parova (za brojanje konflikata)
    """
    starts = np.asarray(starts, float)
    goals = np.asarray(goals, float)
    n = len(starts)
    if n < 2:
        return float("inf"), (0, 0), 0.0, np.array([])
    i, j = np.triu_indices(n, 1)
    a = starts[i] - starts[j]
    d = (goals[i] - goals[j]) - a
    dd = np.einsum("ij,ij->i", d, d)
    ad = np.einsum("ij,ij->i", a, d)
    s = np.zeros_like(dd)
    moving = dd > 1e-12
    s[moving] = np.clip(-ad[moving] / dd[moving], 0.0, 1.0)
    rel = a + s[:, None] * d
    dists = np.sqrt(np.einsum("ij,ij->i", rel, rel))
    k = int(np.argmin(dists))
    return float(dists[k]), (int(i[k]), int(j[k])), float(s[k]), dists


def required_spacing(d_safe):
    """Najmanji razmak točaka u formacijama koji JAMČI sigurnu udaljenost d_safe
    tijekom prijelaza (uz mađarsku dodjelu s kvadratnom cijenom): sqrt(2)*d_safe."""
    return float(np.sqrt(2.0) * d_safe)


# ============================================================================
# SVJETLOSNI EFEKTI (lights)
# ============================================================================
# Svjetlosni efekti (LED) sinkronizirani s gibanjem dronova.
#
# Efekt računa boju za svaku točku formacije u ovisnosti o
#   * položaju točke              -> PROSTORNI uzorak (npr. gradijent, duga)
#   * vremenu od dolaska u formaciju -> VREMENSKI uzorak (npr. pulsiranje)
#   * oboje                        -> prostorno-vremenski uzorak (val, 'chase')
# Dron preuzima boju točke koja mu je dodijeljena.
#
# Sinkronizacija sa gibanjem: tijekom prijelaza boja se mijenja ISTIM profilom
# s(tau) kao i položaj (vidi show.py):
#     c_i(t) = (1 - s) * c_i,poc + s * c_i,cilj
# pa promjena boje počinje i završava točno kad i let, a u formaciju dron stiže
# upravo s bojom koju efekt traži u trenutku t = 0.
#
# Boje su RGB vrijednosti u rasponu [0, 1]. Točke koje nisu dio uzorka
# (rezerva) uvijek su ugašene (0, 0, 0).


COLORS = {
    "bijela": (1.0, 1.0, 1.0),
    "topla_bijela": (1.0, 0.82, 0.55),
    "crvena": (1.0, 0.08, 0.12),
    "narancasta": (1.0, 0.45, 0.0),
    "zuta": (1.0, 0.85, 0.1),
    "zelena": (0.1, 1.0, 0.3),
    "cijan": (0.0, 0.9, 1.0),
    "plava": (0.1, 0.3, 1.0),
    "ljubicasta": (0.6, 0.2, 1.0),
    "ruzicasta": (1.0, 0.3, 0.7),
    "crna": (0.0, 0.0, 0.0),
}


def color(c):
    """Boja zadana imenom iz COLORS ili kao (r, g, b) -> numpy niz."""
    if isinstance(c, str):
        if c not in COLORS:
            raise ValueError(f"Nepoznata boja '{c}'. Dostupne: {', '.join(COLORS)}")
        c = COLORS[c]
    return np.asarray(c, float)


def hsv_to_rgb(h, s, v):
    """Pretvorba HSV -> RGB za nizove (h u [0, 1), periodično)."""
    h = np.mod(np.asarray(h, float), 1.0)
    s = np.broadcast_to(np.asarray(s, float), h.shape)
    v = np.broadcast_to(np.asarray(v, float), h.shape)
    h6 = h * 6.0
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    conds = [i == k for k in range(6)]
    r = np.select(conds, [v, q, p, p, t, v])
    g = np.select(conds, [t, v, v, q, p, p])
    b = np.select(conds, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


class Effect:
    """Svjetlosni efekt. Primjeri:

        Effect('solid', color='bijela')
        Effect('gradient', bottom='plava', top='ruzicasta')
        Effect('rainbow', speed=0.1)
        Effect('pulse', color='crvena', period=1.5)
        Effect('wave', a='plava', b='cijan', wavelength=10, speed=4)
        Effect('chase', color='zuta', period=3)
        Effect('sparkle', color='bijela')
    """

    DESCRIPTIONS = {
        "solid": "jednobojno (statično)",
        "gradient": "gradijent po visini (prostorni uzorak)",
        "rainbow": "duga po kutu oko središta (prostorni uzorak, rotira u vremenu)",
        "pulse": "pulsiranje svjetline (vremenski uzorak)",
        "wave": "putujući val (prostorno-vremenski uzorak)",
        "chase": "svjetlo koje kruži po uzorku (prostorno-vremenski uzorak)",
        "sparkle": "svjetlucanje (vremenski uzorak)",
    }

    DEFAULTS = {
        "solid": dict(color="bijela"),
        "gradient": dict(bottom="plava", top="ruzicasta"),
        "rainbow": dict(speed=0.0),
        "pulse": dict(color="crvena", period=1.5, low=0.15),
        "wave": dict(a="plava", b="cijan", wavelength=10.0, speed=4.0, axis=0),
        "chase": dict(color="zuta", period=3.0, tail=0.25, low=0.08),
        "sparkle": dict(color="bijela", low=0.1, seed=1),
    }

    def __init__(self, kind="solid", **params):
        if kind not in self.DEFAULTS:
            raise ValueError(f"Nepoznat efekt '{kind}'. Dostupni: {', '.join(self.DEFAULTS)}")
        unknown = set(params) - set(self.DEFAULTS[kind])
        if unknown:
            raise ValueError(f"Efekt '{kind}' nema parametre: {', '.join(sorted(unknown))}")
        self.kind = kind
        self.params = {**self.DEFAULTS[kind], **params}

    def describe(self):
        return self.DESCRIPTIONS[self.kind]

    def __repr__(self):
        return f"Effect({self.kind!r}, {self.params})"

    def colors(self, formation, t):
        """Boje (N, 3) za sve točke formacije u trenutku t [s] od dolaska u formaciju."""
        n = formation.n
        out = np.zeros((n, 3))
        act = formation.active
        if act.any():
            out[act] = np.clip(self._active_colors(formation.points[act], float(t)), 0.0, 1.0)
        return out

    def _active_colors(self, P, t):
        k = self.kind
        p = self.params
        n = len(P)
        if k == "solid":
            return np.tile(color(p["color"]), (n, 1))

        if k == "gradient":
            z = P[:, 2]
            w = (z - z.min()) / max(z.max() - z.min(), 1e-9)
            return (1 - w)[:, None] * color(p["bottom"]) + w[:, None] * color(p["top"])

        if k == "rainbow":
            c = (P.max(0) + P.min(0)) / 2
            ang = np.arctan2(P[:, 2] - c[2], P[:, 0] - c[0])
            return hsv_to_rgb(ang / (2 * np.pi) + p["speed"] * t, 1.0, 1.0)

        if k == "pulse":
            b = p["low"] + (1 - p["low"]) * 0.5 * (1 + np.cos(2 * np.pi * t / p["period"]))
            return np.tile(color(p["color"]) * b, (n, 1))

        if k == "wave":
            x = P[:, int(p["axis"])]
            w = 0.5 * (1 + np.cos(2 * np.pi * (x - p["speed"] * t) / p["wavelength"]))
            return (1 - w)[:, None] * color(p["a"]) + w[:, None] * color(p["b"])

        if k == "chase":
            # redoslijed točaka u formaciji = redoslijed po krivulji (npr. po krugu)
            head = (t / p["period"]) % 1.0
            behind = (head - np.arange(n) / n) % 1.0
            b = p["low"] + (1 - p["low"]) * np.exp(-behind / p["tail"])
            return b[:, None] * color(p["color"])

        if k == "sparkle":
            rng = np.random.default_rng(p["seed"])
            f = rng.uniform(0.6, 1.6, n)
            phase = rng.uniform(0, 2 * np.pi, n)
            s = 0.5 * (1 + np.sin(2 * np.pi * f * t + phase))
            b = p["low"] + (1 - p["low"]) * s ** 6
            return b[:, None] * color(p["color"])

        raise AssertionError(k)


# ============================================================================
# PLAN PREDSTAVE (show)
# ============================================================================
# Plan cijele predstave: niz formacija s prijelazima između njih.
#
# Predstava se sastoji od segmenata dviju vrsta:
#     'prijelaz'     - let iz jedne formacije u drugu (vidi trajectory.py)
#     'zadrzavanje'  - roj miruje u formaciji i izvodi svjetlosni efekt
#
# Plan se izračuna JEDNOM unaprijed (dodjela, trajanja, provjera razmaka), a
# zatim se za bilo koji trenutak t funkcijom state(t) dobiva stanje cijelog roja:
# položaj, brzina, ubrzanje i boja svakog drona. Isti kod koriste i offline
# simulacija (run_offline.py) i ROS 2 čvor koji vodi dronove u Gazebu.
#
# Tijek predstave:
#     Na tlu -> prijelaz -> formacija 1 -> prijelaz -> formacija 2 -> ... -> slijetanje


@dataclass
class Step:
    """Jedan korak predstave: formacija, koliko dugo roj u njoj ostaje i efekt."""
    formation: Formation
    hold: float          # trajanje zadržavanja u formaciji [s]
    effect: Effect


@dataclass
class Segment:
    kind: str                 # 'prijelaz' ili 'zadrzavanje'
    label: str
    t0: float                 # početak segmenta [s]
    T: float                  # trajanje segmenta [s]
    p0: np.ndarray            # (N, 3) položaji na početku
    p1: np.ndarray            # (N, 3) položaji na kraju
    c0: Optional[np.ndarray]  # (N, 3) boje na početku prijelaza
    c1: Optional[np.ndarray]  # (N, 3) boje na kraju prijelaza
    slots: np.ndarray         # (N,) indeks točke ciljne formacije za svaki dron
    formation: Formation      # ciljna formacija
    effect: Optional[Effect] = None
    L_max: float = 0.0        # najdulji put u prijelazu [m]
    min_sep: float = float("inf")   # najmanja međusobna udaljenost [m]
    min_pair: tuple = (0, 0)
    min_s: float = 0.0

    @property
    def t1(self):
        return self.t0 + self.T


class SwarmState(NamedTuple):
    t: float
    pos: np.ndarray   # (N, 3) položaj [m]
    vel: np.ndarray   # (N, 3) brzina [m/s]
    acc: np.ndarray   # (N, 3) ubrzanje [m/s^2]
    col: np.ndarray   # (N, 3) boja LED-a, RGB u [0, 1]
    segment: int      # indeks trenutnog segmenta


class ShowPlan:
    """Unaprijed izračunat plan predstave."""

    def __init__(self, start: Formation, steps, *, v_max=3.0, a_max=1.5, d_safe=1.5,
                 track_margin=0.0, assignment="hungarian", ground_hold=3.0, end_hold=3.0,
                 name="predstava"):
        self.start = start
        self.steps = list(steps)
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.d_safe = float(d_safe)
        # Rezerva za pogrešku praćenja: ako svaki dron ostaje unutar e od svoje
        # reference, stvarna udaljenost je najmanje (planirana - 2e). Zato plan mora
        # imati razmak barem d_sig + 2e.
        self.track_margin = float(track_margin)
        self.d_plan = self.d_safe + 2.0 * self.track_margin
        self.assignment = assignment
        self.ground_hold = float(ground_hold)
        self.end_hold = float(end_hold)
        self.name = name
        self.n = start.n
        self._compile()

    # ------------------------------------------------------------------
    def _compile(self):
        n = self.n
        for st in self.steps:
            if st.formation.n != n:
                raise ValueError(f"Formacija '{st.formation.name}' ima {st.formation.n} "
                                 f"točaka, a roj ima {n} dronova.")
        off = Effect("solid", color="crna")

        pos = self.start.points.copy()
        slots = np.arange(n)
        prev_form, prev_eff, prev_T = self.start, off, self.ground_hold

        segs = [Segment("zadrzavanje", "Na tlu", 0.0, self.ground_hold, pos, pos, None, None,
                        slots, self.start, off)]
        t = self.ground_hold

        plan = self.steps + [Step(self.start, self.end_hold, off)]
        for k, st in enumerate(plan):
            landing = k == len(plan) - 1
            target_name = "Slijetanje" if landing else st.formation.name

            # 1) dodjela dronova točkama nove formacije
            perm = assign(pos, st.formation.points, self.assignment)
            goal = st.formation.points[perm]
            # 2) trajanje prijelaza prema ograničenjima brzine i ubrzanja
            T, L = transition_duration(pos, goal, self.v_max, self.a_max)
            # 3) točna provjera najmanje međusobne udaljenosti
            dmin, pair, smin, _ = pairwise_min_separation(pos, goal)
            # 4) boje na početku i kraju prijelaza (sinkronizacija svjetla i gibanja)
            c0 = prev_eff.colors(prev_form, prev_T)[slots]
            c1 = st.effect.colors(st.formation, 0.0)[perm]

            segs.append(Segment("prijelaz", f"{prev_form.name} → {target_name}", t, T, pos, goal,
                                c0, c1, perm, st.formation, None, L, dmin, pair, smin))
            t += T
            segs.append(Segment("zadrzavanje", "Na tlu (kraj)" if landing else st.formation.name,
                                t, st.hold, goal, goal, None, None, perm, st.formation, st.effect))
            t += st.hold
            pos, slots, prev_form, prev_eff, prev_T = goal, perm, st.formation, st.effect, st.hold

        self.segments = segs
        self.duration = t
        self._t0 = np.array([s.t0 for s in segs])
        self.transitions = [s for s in segs if s.kind == "prijelaz"]
        self.min_separation = min(s.min_sep for s in self.transitions)
        self.safe = self.min_separation >= self.d_plan - 1e-9

    # ------------------------------------------------------------------
    def segment_index(self, t):
        k = int(np.searchsorted(self._t0, t, side="right") - 1)
        return max(0, min(k, len(self.segments) - 1))

    def state(self, t) -> SwarmState:
        """Stanje roja u trenutku t [s] od početka predstave."""
        t = float(np.clip(t, 0.0, self.duration))
        k = self.segment_index(t)
        seg = self.segments[k]
        if seg.kind == "prijelaz":
            s, ds, dds = min_jerk((t - seg.t0) / seg.T)
            delta = seg.p1 - seg.p0
            pos = seg.p0 + s * delta
            vel = (ds / seg.T) * delta
            acc = (dds / seg.T ** 2) * delta
            col = (1 - s) * seg.c0 + s * seg.c1
        else:
            pos = seg.p0.copy()
            vel = np.zeros_like(pos)
            acc = np.zeros_like(pos)
            col = seg.effect.colors(seg.formation, t - seg.t0)[seg.slots]
        return SwarmState(t, pos, vel, acc, col, k)

    def sample(self, dt=0.05):
        """Uzorkuje cijelu predstavu: vremena (K,), položaji i boje (K, N, 3), segmenti (K,)."""
        times = np.arange(0.0, self.duration + 1e-9, dt)
        P = np.empty((len(times), self.n, 3))
        C = np.empty((len(times), self.n, 3))
        S = np.empty(len(times), dtype=int)
        for k, t in enumerate(times):
            st = self.state(t)
            P[k], C[k], S[k] = st.pos, st.col, st.segment
        return times, P, C, S

    # ------------------------------------------------------------------
    def report_lines(self):
        lines = [
            f"Predstava '{self.name}': {self.n} dronova, trajanje {self.duration:.1f} s",
            f"Dodjela: {METHOD_NAMES.get(self.assignment, self.assignment)}; "
            f"d_sig = {self.d_safe:.2f} m, rezerva za praćenje e = {self.track_margin:.2f} m, "
            f"v_max = {self.v_max:.1f} m/s, a_max = {self.a_max:.1f} m/s^2",
            "Prijelazi:",
        ]
        for i, s in enumerate(self.transitions, 1):
            ok = "OK" if s.min_sep >= self.d_plan - 1e-9 else "PREBLIZU!"
            lines.append(
                f"  {i:2d}. {s.label:<32s} T = {s.T:5.1f} s, najdulji put {s.L_max:5.1f} m, "
                f"min. razmak {s.min_sep:5.2f} m (dronovi {s.min_pair[0]} i {s.min_pair[1]})  {ok}")
        verdict = "SIGURNO" if self.safe else "UPOZORENJE: narušena sigurna udaljenost!"
        lines.append(f"Najmanja udaljenost u planu: {self.min_separation:.2f} m "
                     f"(zahtjev >= d_sig + 2e = {self.d_plan:.2f} m) -> {verdict}")
        return lines

    def report(self):
        return "\n".join(self.report_lines())


# ============================================================================
# DEFINICIJE PREDSTAVA (shows)
# ============================================================================
# Definicije predstava. OVDJE se mijenja što roj prikazuje.
#
# Svaki korak predstave je Step(formacija, trajanje_zadrzavanja_s, efekt).
# Dostupne formacije: krug, srce, zvijezda, kugla, zavojnica, ekran, tekst
# Dostupni efekti:    solid, gradient, rainbow, pulse, wave, chase, sparkle
# Dostupne boje:      vidi lights.COLORS


SHOWS = ("test", "demo")

# Pretpostavljena najveća pogreška praćenja putanje [m] (provjerava se u simulaciji)
TRACKING_MARGIN = 0.25
# Mala dodatna rezerva na razmak točaka (2 %)
SPACING_MARGIN = 1.02


def spacing_for(d_safe, track_margin=TRACKING_MARGIN):
    """Razmak točaka u formacijama [m]: sqrt(2) * (d_sig + 2e) * 1.02.

    Uz mađarsku dodjelu i usklađene putanje plan tada nikad nema dva drona
    bliža od d_sig + 2e, a stvarni let (pogreška praćenja <= e) nikad bliža od d_sig."""
    return required_spacing(d_safe + 2.0 * track_margin) * SPACING_MARGIN


def start_formation(n, d_safe=1.5):
    """Početni raspored dronova na tlu (koristi ga i generator Gazebo svijeta)."""
    return ground_grid(n, spacing_for(d_safe))


def build_show(name="demo", n=25, d_safe=1.5, v_max=3.0, a_max=1.5, assignment="hungarian"):
    """Gradi plan predstave.

    name       - 'test' (jedan krug, za prvu provjeru) ili 'demo' (cijela predstava)
    n          - broj dronova
    d_safe     - sigurna međusobna udaljenost dronova [m]
    v_max      - najveća brzina drona [m/s]
    a_max      - najveće ubrzanje drona [m/s^2]
    assignment - 'hungarian', 'greedy' ili 'random'
    """
    sp = spacing_for(d_safe)
    start = start_formation(n, d_safe)

    if name == "test":
        steps = [
            Step(make("krug", n, sp), 8.0, Effect("solid", color="bijela")),
        ]
    elif name == "demo":
        steps = [
            Step(make("krug", n, sp), 8.0, Effect("chase", color="zuta", period=3.0, tail=0.35, low=0.12)),
            Step(make("srce", n, sp), 8.0, Effect("pulse", color="crvena", period=1.6)),
            Step(make("zvijezda", n, sp), 8.0, Effect("rainbow", speed=0.25)),
            Step(make("kugla", n, sp), 8.0, Effect("gradient", bottom="plava", top="ruzicasta")),
            Step(make("ekran", n, sp), 10.0,
                 Effect("wave", a="plava", b="cijan", wavelength=5 * sp, speed=2.5 * sp)),
            Step(make("tekst", n, sp, content="FSB"), 8.0, Effect("sparkle", color="topla_bijela", low=0.45)),
            Step(make("zavojnica", n, sp), 8.0, Effect("rainbow", speed=0.5)),
        ]
    else:
        raise ValueError(f"Nepoznata predstava '{name}'. Dostupne: {', '.join(SHOWS)}")

    return ShowPlan(start, steps, v_max=v_max, a_max=a_max, d_safe=d_safe,
                    track_margin=TRACKING_MARGIN, assignment=assignment, name=name)


# ============================================================================
# ZAKON UPRAVLJANJA REGULATORA ROJA (control)
# ============================================================================
# Zakon upravljanja kojim regulator roja vodi dronove u Gazebu.
#
# Model drona u Gazebu ima sustav VelocityControl: prima naredbu BRZINE, a
# fizikalni pogon (motori, stav) je apstrahiran. Zato je regulator položaja
# proporcionalni s unaprijednom vezom po brzini:
#
#     v_cmd = v_ref + Kp * (p_ref - p)      ,  |v_cmd| <= v_max
#
# Unaprijedna veza v_ref (iz plana) daje gotovo svu potrebnu brzinu, a
# proporcionalni član ispravlja preostalu pogrešku. Naredba se zadaje u
# koordinatnom sustavu tijela drona, pa se pretvara iz svjetskog sustava.
#
# Ovaj modul nema ROS ovisnosti, pa se može testirati bez ROS-a.


def quat_to_rot(q):
    """Rotacijska matrica iz kvaterniona q = (x, y, z, w) (tijelo -> svijet)."""
    x, y, z, w = np.asarray(q, float) / max(np.linalg.norm(q), 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def world_to_body(q, v_world):
    """Vektor iz svjetskog u koordinatni sustav tijela."""
    return quat_to_rot(q).T @ np.asarray(v_world, float)


def velocity_command(p, p_ref, v_ref, kp, v_max):
    """Naredba brzine u svjetskom sustavu [m/s]."""
    v = np.asarray(v_ref, float) + kp * (np.asarray(p_ref, float) - np.asarray(p, float))
    n = np.linalg.norm(v)
    if n > v_max:
        v = v * (v_max / n)
    return v


class OdomFrameFix:
    """Ispravlja odometriju ako je Gazebo javlja RELATIVNO na početni položaj drona.

    Svi dronovi kreću s visine z0 (npr. 0.15 m). Ako prvi primljeni položaj
    ima z ~ 0, a očekivani z0 nije 0, odometrija je relativna i svim daljnjim
    porukama tog drona dodaje se njegov početni položaj. Ako je odometrija već
    u svjetskom sustavu, ništa se ne mijenja."""

    def __init__(self, expected_start):
        self.expected = np.asarray(expected_start, float)
        self.offset = np.zeros_like(self.expected)
        self.decided = np.zeros(len(self.expected), dtype=bool)

    def correct(self, i, p):
        p = np.asarray(p, float)
        if not self.decided[i]:
            self.decided[i] = True
            z0 = self.expected[i, 2]
            if abs(p[2]) < 0.05 and abs(z0) > 0.1 and np.linalg.norm(p) < 0.2:
                self.offset[i] = self.expected[i] - p
        return p + self.offset[i]

    @property
    def relative(self):
        return bool(np.any(np.linalg.norm(self.offset, axis=1) > 0))


# ============================================================================
# GENERATOR GAZEBO SVIJETA (world_gen)
# ============================================================================
# Generira Gazebo (SDF) svijet s N dronova na početnim položajima predstave.
#
# Model drona je namjerno jednostavan (kućište, 4 propelera, LED kugla):
#   * sustav VelocityControl  - prima naredbu brzine na temi /model/drone_i/cmd_vel
#   * sustav OdometryPublisher - objavljuje položaj na temi /model/drone_i/odometry
#   * LED kugla ima jedinstveno ime (led_drone_i), pa joj čvor 'gazebo_leds' može
#     mijenjati boju porukom MaterialColor na temi /world/drone_show/material_color
# Gravitacija je isključena: pretpostavlja se da autopilot drona (niži sloj
# regulacije) kompenzira težinu i ostvaruje zadanu brzinu. Tako je simulacija
# lagana i za slabije računalo, a algoritam se ispituje na razini roja.
#
# Scena je noćna (tamno nebo i tlo), da se boje LED-ova dobro vide, a kamera
# Gazebo prozora postavlja se ispred predstave tako da sve formacije stanu u kadar.
#
# Pokretanje bez ROS-a (samo zapis datoteke):
#     python3 drone_show_jezgra.py --n 25 --out drone_show.sdf


WORLD_NAME = "drone_show"
MATERIAL_COLOR_TOPIC = f"/world/{WORLD_NAME}/material_color"

_HEADER = """<?xml version="1.0" ?>
<!-- Generirano: drone_show/world_gen.py  ({n} dronova) -->
<sdf version="1.9">
  <world name="{world}">
    <physics name="fizika" type="ignored">
      <max_step_size>{step}</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <!-- Gravitacija isključena: autopilot drona kompenzira težinu (vidi world_gen.py) -->
    <gravity>0 0 0</gravity>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
{gui}
    <scene>
      <ambient>0.12 0.12 0.15 1</ambient>
      <background>0.01 0.01 0.03 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>

    <light type="directional" name="mjesecina">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 50 0 0 0</pose>
      <diffuse>0.3 0.3 0.36 1</diffuse>
      <specular>0.05 0.05 0.05 1</specular>
      <direction>-0.4 0.3 -1</direction>
    </light>

    <model name="tlo">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>300 300</size></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>300 300</size></plane></geometry>
          <material><ambient>0.04 0.05 0.04 1</ambient><diffuse>0.06 0.07 0.06 1</diffuse></material>
        </visual>
      </link>
    </model>
"""

_ROTOR = """        <visual name="propeler_{k}">
          <pose>{x} {y} 0.04 0 0 0</pose>
          <geometry><cylinder><radius>0.07</radius><length>0.01</length></cylinder></geometry>
          <material><ambient>0.3 0.3 0.3 1</ambient><diffuse>0.4 0.4 0.4 1</diffuse></material>
        </visual>
"""

_DRONE = """
    <model name="{name}">
      <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>
      <link name="base_link">
        <inertial>
          <mass>0.5</mass>
          <inertia>
            <ixx>0.0042</ixx><iyy>0.0042</iyy><izz>0.0075</izz>
            <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>
          </inertia>
        </inertial>
        <collision name="collision">
          <geometry><box><size>0.30 0.30 0.10</size></box></geometry>
        </collision>
        <visual name="kuciste">
          <geometry><box><size>0.20 0.20 0.06</size></box></geometry>
          <material><ambient>0.15 0.15 0.18 1</ambient><diffuse>0.2 0.2 0.25 1</diffuse></material>
        </visual>
{rotors}        <visual name="{led}">
          <pose>0 0 -0.12 0 0 0</pose>
          <geometry><sphere><radius>{led_r}</radius></sphere></geometry>
          <material>
            <ambient>0.05 0.05 0.05 1</ambient><diffuse>0.05 0.05 0.05 1</diffuse>
            <specular>0 0 0 1</specular><emissive>0.05 0.05 0.05 1</emissive>
          </material>
        </visual>
      </link>
      <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl"/>
      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <odom_frame>world</odom_frame>
        <robot_base_frame>{name}</robot_base_frame>
        <dimensions>3</dimensions>
        <odom_publish_frequency>{odom_hz}</odom_publish_frequency>
      </plugin>
    </model>
"""

_FLOATING = """<gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="width" type="double">5</property>
          <property key="height" type="double">5</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
        </gz-gui>"""

_GUI_PLUGINS = """
      <plugin filename="MinimalScene" name="3D View">
        <gz-gui>
          <title>3D View</title>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">docked</property>
        </gz-gui>
        <engine>{engine}</engine>
        <scene>scene</scene>
        <ambient_light>0.12 0.12 0.15</ambient_light>
        <background_color>0.01 0.01 0.03</background_color>
        <camera_pose>{camera}</camera_pose>
        <camera_clip><near>0.25</near><far>5000</far></camera_clip>
      </plugin>
      <plugin filename="GzSceneManager" name="Scene Manager">
        {floating}
      </plugin>
      <plugin filename="InteractiveViewControl" name="Interactive view control">
        {floating}
      </plugin>
      <plugin filename="CameraTracking" name="Camera Tracking">
        {floating}
      </plugin>
      <plugin filename="MarkerManager" name="Marker manager">
        {floating}
      </plugin>
      <plugin filename="WorldControl" name="World control">
        <gz-gui>
          <title>World control</title>
          <property type="bool" key="showTitleBar">false</property>
          <property type="bool" key="resizable">false</property>
          <property type="double" key="height">72</property>
          <property type="double" key="z">1</property>
          <property type="string" key="state">floating</property>
          <anchors target="3D View">
            <line own="left" target="left"/>
            <line own="bottom" target="bottom"/>
          </anchors>
        </gz-gui>
        <play_pause>true</play_pause>
        <step>true</step>
        <start_paused>false</start_paused>
        <use_event>true</use_event>
      </plugin>
      <plugin filename="WorldStats" name="World stats">
        <gz-gui>
          <title>World stats</title>
          <property type="bool" key="showTitleBar">false</property>
          <property type="bool" key="resizable">false</property>
          <property type="double" key="height">110</property>
          <property type="double" key="width">290</property>
          <property type="double" key="z">1</property>
          <property type="string" key="state">floating</property>
          <anchors target="3D View">
            <line own="right" target="right"/>
            <line own="bottom" target="bottom"/>
          </anchors>
        </gz-gui>
        <sim_time>true</sim_time>
        <real_time>true</real_time>
        <real_time_factor>true</real_time_factor>
        <iterations>true</iterations>
      </plugin>
"""

_GUI = """
    <gui fullscreen="0">{plugins}
    </gui>
"""

# Samostalna konfiguracija Gazebo prozora (gz sim -g --gui-config ...): samo 3D prikaz,
# pomicanje kamere, tipke play/pauza i statistika. Bez popisa entiteta i preglednika
# svojstava, koji na slabijem računalu (softversko crtanje) troše puno procesora.
_GUI_CONFIG = """<?xml version="1.0"?>
<window>
  <width>{width}</width>
  <height>{height}</height>
  <style material_theme="Dark" material_primary="DeepOrange" material_accent="LightBlue"/>
  <menus><drawer default="false"></drawer></menus>
  <dialog_on_exit>false</dialog_on_exit>
</window>
{plugins}
"""


def drone_name(i):
    return f"drone_{i}"


def led_name(i):
    """Ime LED vizuala drona i (jedinstveno, da mu se može mijenjati boja)."""
    return f"led_{drone_name(i)}"


def camera_pose(points):
    """Položaj kamere ispred predstave (na strani -y, gleda prema +y) tako da sve
    točke stanu u kadar (vidno polje kamere oko 60 x 34 stupnja, uz rezervu)."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    cx, cy, cz = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (min(zs) + max(zs)) / 2
    half_h = (max(zs) - min(zs)) / 2 + 1.5
    half_w = (max(xs) - min(xs)) / 2 + 1.5
    dist = 1.1 * max(half_h / math.tan(0.29), half_w / math.tan(0.5)) + (max(ys) - min(ys)) / 2
    return f"{cx:.3f} {cy - dist:.3f} {cz:.3f} 0 0 1.5708"


def make_world_sdf(start_points, odom_hz=30, step=0.01, world=WORLD_NAME,
                   view_points=None, engine="ogre2", led_radius=0.2):
    """SDF tekst svijeta s dronovima na položajima start_points (N, 3).

    view_points - točke koje kamera Gazebo prozora mora obuhvatiti (npr. sve
                  formacije predstave); ako nisu zadane, Gazebo koristi svoju kameru.
    """
    gui = ""
    if view_points is not None and len(view_points):
        gui = _GUI.format(plugins=_GUI_PLUGINS.format(engine=engine, camera=camera_pose(view_points),
                                                      floating=_FLOATING))
    rotors = "".join(_ROTOR.format(k=k, x=x, y=y) for k, (x, y) in
                     enumerate([(0.13, 0.13), (-0.13, 0.13), (-0.13, -0.13), (0.13, -0.13)]))
    parts = [_HEADER.format(n=len(start_points), world=world, step=step, gui=gui)]
    for i, (x, y, z) in enumerate(start_points):
        parts.append(_DRONE.format(name=drone_name(i), led=led_name(i), led_r=led_radius,
                                   x=x, y=y, z=z, rotors=rotors, odom_hz=odom_hz))
    parts.append("  </world>\n</sdf>\n")
    return "".join(parts)


def make_gui_config(view_points, engine="ogre2", width=1000, height=640):
    """Lagana konfiguracija Gazebo prozora s kamerom usmjerenom na predstavu."""
    plugins = _GUI_PLUGINS.format(engine=engine, camera=camera_pose(view_points), floating=_FLOATING)
    return _GUI_CONFIG.format(width=width, height=height, plugins=plugins)


def world_gen_main():
    ap = argparse.ArgumentParser(description="Generira Gazebo svijet s N dronova")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--d-sig", type=float, default=1.5)
    ap.add_argument("--out", default="drone_show.sdf")
    a = ap.parse_args()
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(make_world_sdf(start_formation(a.n, a.d_sig).points))
    print(f"Spremljeno: {a.out}")





if __name__ == "__main__":
    world_gen_main()
