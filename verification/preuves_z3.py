"""Preuves formelles (z3, arithmétique réelle exacte) des invariants numériques du projet.

Chaque preuve cherche un contre-exemple à la négation de l'invariant : `unsat` = invariant prouvé
pour TOUTES les valeurs réelles du domaine. `sat` = contre-exemple (affiché).
"""
import sys

from z3 import (And, If, Implies, Not, Or, Real, RealVal, Solver, sat, unsat, set_param)

set_param("timeout", 60000)
RESULTATS = []


def prouver(nom, hypotheses, conclusion):
    s = Solver()
    s.add(*hypotheses)
    s.add(Not(conclusion))
    r = s.check()
    etat = "PROUVÉ" if r == unsat else "CONTRE-EXEMPLE" if r == sat else "INCONNU"
    detail = ""
    if r == sat:
        detail = str(s.model())
    RESULTATS.append((nom, etat, detail))
    print(f"[{etat:14}] {nom}" + (f"\n                 {detail}" if detail else ""))


def absv(x):
    return If(x >= 0, x, -x)


# ---------------------------------------------------------------------------------------------
# loupe-regard : interface.loupe(x, p, a, b, g), déformation de Sarkar et Brown
# ---------------------------------------------------------------------------------------------
def loupe(x, p, a, b, g):
    """Transcription exacte de interface.loupe pour p déjà dans [a, b] et g > 0."""
    dmax = If(x >= p, b - p, p - a)
    d = absv(x - p) / dmax
    k = dmax * (g + 1) * d / (g * d + 1)
    return If(dmax <= 0, x, If(x - p >= 0, p + k, p - k))


a, b, p, g, x, y = Real("a"), Real("b"), Real("p"), Real("g"), Real("x"), Real("y")
dom = [a < b, a <= p, p <= b, g > 0, g <= 5]   # BORNES["ecran.loupe"] = (0, 5) ; g = 0 : identité
prouver("loupe : [a, b] -> [a, b]", dom + [a <= x, x <= b],
        And(a <= loupe(x, p, a, b, g), loupe(x, p, a, b, g) <= b))
prouver("loupe : bords et foyer fixes", dom,
        And(loupe(a, p, a, b, g) == a, loupe(b, p, a, b, g) == b, loupe(p, p, a, b, g) == p))
prouver("loupe : strictement croissante (l'ordre des frontières est gardé, bisect valide)",
        dom + [a <= x, x < y, y <= b], loupe(x, p, a, b, g) < loupe(y, p, a, b, g))
x0, x1 = Real("x0"), Real("x1")
prouver("loupe : la case qui contient le foyer le contient encore après déformation",
        dom + [a <= x0, x0 <= p, p < x1, x1 <= b],
        And(loupe(x0, p, a, b, g) <= p, p < loupe(x1, p, a, b, g)))
# grossissement : pente au foyer g + 1, au bord 1 / (g + 1) (dérivée de (g+1)d/(gd+1))
d = Real("d")
f = lambda t: (g + 1) * t / (g * t + 1)   # noqa: E731
prouver("loupe : grossit près du foyer (f(d) >= d) et ne dépasse jamais g+1 fois l'écart",
        [g > 0, d > 0, d <= 1], And(f(d) >= d, f(d) <= (g + 1) * d))

# ---------------------------------------------------------------------------------------------
# main.poids_recalibration : min(max((0.9 - e) / (0.9 - 0.5), 0), 1)
# ---------------------------------------------------------------------------------------------
e = Real("e")
poids = If((RealVal("0.9") - e) / RealVal("0.4") < 0, 0,
           If((RealVal("0.9") - e) / RealVal("0.4") > 1, 1, (RealVal("0.9") - e) / RealVal("0.4")))
prouver("poids_recalibration ∈ [0, 1]", [e >= 0], And(poids >= 0, poids <= 1))
prouver("poids_recalibration = 1 si écart <= 0,5 ; = 0 si écart >= 0,9", [e >= 0],
        And(Implies(e <= RealVal("0.5"), poids == 1), Implies(e >= RealVal("0.9"), poids == 0)))
e2 = Real("e2")
poids2 = If((RealVal("0.9") - e2) / RealVal("0.4") < 0, 0,
            If((RealVal("0.9") - e2) / RealVal("0.4") > 1, 1, (RealVal("0.9") - e2) / RealVal("0.4")))
prouver("poids_recalibration décroissant avec l'écart", [0 <= e, e <= e2], poids2 <= poids)

# ---------------------------------------------------------------------------------------------
# One Euro : x_hat = a x + (1 - a) x_prev avec a = 1 / (1 + tau / dt), tau > 0, dt >= 1e-3
# => la sortie reste dans l'enveloppe convexe des entrées (par récurrence)
# ---------------------------------------------------------------------------------------------
tau, dt, xp, xn, lo, hi = Real("tau"), Real("dt"), Real("xp"), Real("xn"), Real("lo"), Real("hi")
alpha = 1 / (1 + tau / dt)
xh = alpha * xn + (1 - alpha) * xp
prouver("One Euro : alpha ∈ (0, 1]", [tau > 0, dt >= RealVal("0.001")], And(alpha > 0, alpha <= 1))
prouver("One Euro : un pas reste dans [min, max] (récurrence : enveloppe convexe des mesures)",
        [tau > 0, dt >= RealVal("0.001"), lo <= xp, xp <= hi, lo <= xn, xn <= hi], And(lo <= xh, xh <= hi))

# ---------------------------------------------------------------------------------------------
# fusion.FiltreFusion
# ---------------------------------------------------------------------------------------------
vv, vm, mv, mm = Real("var_v"), Real("var_m"), Real("moy_v2"), Real("moy_modele")
regard = (mv / vv + mm / vm) / (1 / vv + 1 / vm)
w_v2 = vm / (vv + vm)
prouver("fusion : poids de la v2 ∈ (0, 1)", [vv > 0, vm > 0], And(w_v2 > 0, w_v2 < 1))
prouver("fusion : regard fusionné entre les deux moyennes (par axe)", [vv > 0, vm > 0],
        And(regard >= If(mv < mm, mv, mm), regard <= If(mv > mm, mv, mm)))
prouver("fusion : poids() est bien le poids utilisé par _estimer", [vv > 0, vm > 0],
        regard == w_v2 * mv + (1 - w_v2) * mm)
# biais_applique = sign(b) * max(|b| - sigma, 0)
bb, sig = Real("biais"), Real("sigma")
app = If(bb >= 0, 1, -1) * If(absv(bb) - sig > 0, absv(bb) - sig, 0)
prouver("fusion : |biais appliqué| <= |biais| et même signe (seuillage doux)", [sig >= 0],
        And(absv(app) <= absv(bb), app * bb >= 0))
# _suivre_biais : b' = b + a (clip(e, b - L, b + L) - b), a ∈ [0, 1)
aa, ec, L = Real("a"), Real("ecart"), Real("L")
cl = If(ec < bb - L, bb - L, If(ec > bb + L, bb + L, ec))
b2 = bb + aa * (cl - bb)
prouver("fusion : un pas du biais lent bouge d'au plus L (mesure aberrante bornée)",
        [aa >= 0, aa < 1, L >= 0], absv(b2 - bb) <= L)
# Source.ajouter : n' = n q + 1, q = exp(-dt / tau) ∈ [0, qmax] ; n reste dans [1, 1 / (1 - qmax)]
n, q, qmax = Real("n"), Real("q"), Real("qmax")
prouver("fusion : nombre effectif d'images n ∈ [1, 1/(1-qmax)] (récurrence)",
        [qmax >= 0, qmax < 1, q >= 0, q <= qmax, n >= 1, n <= 1 / (1 - qmax)],
        And(n * q + 1 >= 1, n * q + 1 <= 1 / (1 - qmax)))
zz, mo = Real("z"), Real("moyenne")
prouver("fusion : la moyenne d'une source reste entre l'ancienne moyenne et la mesure (1/n ∈ (0, 1])",
        [n >= 1], And(mo + (zz - mo) / n >= If(mo < zz, mo, zz), mo + (zz - mo) / n <= If(mo > zz, mo, zz)))
# _desaccord : gonflement = max(gonflement, k²) >= 1 dès le départ à 1 (récurrence triviale)
gf, kk = Real("gonflement"), Real("k")
prouver("fusion : gonflement >= 1 et croissant dans une fixation", [gf >= 1],
        And(If(gf > kk * kk, gf, kk * kk) >= 1, If(gf > kk * kk, gf, kk * kk) >= gf))

# ---------------------------------------------------------------------------------------------
# v2.g FiltreKalman : mise à jour de covariance P+ = P - P e e^T P / (P00 + r) (e = (1, 0))
# ---------------------------------------------------------------------------------------------
p00, p01, p11, r = Real("p00"), Real("p01"), Real("p11"), Real("r")
s_ = p00 + r
q00, q01, q11 = p00 - p00 * p00 / s_, p01 - p00 * p01 / s_, p11 - p01 * p01 / s_
psd = And(p00 >= 0, p11 >= 0, p00 * p11 - p01 * p01 >= 0)
prouver("Kalman : P semi-définie positive et r > 0 => P+ semi-définie positive",
        [psd, r > 0], And(q00 >= 0, q11 >= 0, q00 * q11 - q01 * q01 >= 0))
prouver("Kalman : la mise à jour ne fait jamais croître la variance de position", [psd, r > 0], q00 <= p00)

# ---------------------------------------------------------------------------------------------
# retour-confiance : ecart_au_dela et plancher
# ---------------------------------------------------------------------------------------------
dx_, dy_, tol, nn = Real("dx"), Real("dy"), Real("tolere"), Real("norme")
kf = (nn - tol) / nn
prouver("confiance : |ecart_au_dela| = max(0, |e| - tolere), même direction",
        [nn > 0, nn * nn == dx_ * dx_ + dy_ * dy_, tol >= 0, nn > tol],
        And((dx_ * kf) ** 2 + (dy_ * kf) ** 2 == (nn - tol) ** 2, kf > 0))
c2 = Real("somme_des_carres")
prouver("confiance : incertitude >= PLANCHER (somme de carrés >= 0)", [c2 >= 0],
        RealVal("0.01") ** 2 + c2 >= RealVal("0.01") ** 2)

# ---------------------------------------------------------------------------------------------
# v2.d calibration riche : toutes les cibles et le cercle « nez » restent dans l'écran
# (s, c = sinus / cosinus : seul compte s, c ∈ [-1, 1] ; k = rampe ∈ [0, 1])
# ---------------------------------------------------------------------------------------------
s1, s2, k_ = Real("sin1"), Real("sin2"), Real("k")
trig = [s1 >= -1, s1 <= 1, s2 >= -1, s2 <= 1, k_ >= 0, k_ <= 1]
px, py = RealVal("0.5") + RealVal("0.42") * s1, RealVal("0.5") + RealVal("0.40") * s2
prouver("riche : la cible de poursuite reste dans [0.08, 0.92] x [0.10, 0.90]", trig,
        And(px >= RealVal("0.08"), px <= RealVal("0.92"), py >= RealVal("0.1"), py <= RealVal("0.9")))
for cx, cy in (("0.3", "0.4"), ("0.7", "0.6")):
    nx = RealVal(cx) + k_ * RealVal("0.22") * s1
    ny = RealVal(cy) - k_ * RealVal("0.30") * s2
    prouver(f"riche : le cercle « nez » autour de ({cx}, {cy}) reste dans l'écran", trig,
            And(nx >= 0, nx <= 1, ny >= 0, ny <= 1))
# position_poursuite : u(t) = t²/(2r) avant r, t - r/2 après ; continuité et dérivée continue en t = r
t_, rr = Real("t"), Real("r")
prouver("riche : u(t) continue et de dérivée continue en t = r (départ sans à-coup)", [rr > 0],
        And(rr * rr / (2 * rr) == rr - rr / 2, rr / rr == 1))

# ---------------------------------------------------------------------------------------------
# main.ModeSafe.hors_zone : zone >= 100 % => tout regard dans l'écran est dans la zone
# ---------------------------------------------------------------------------------------------
z, gx_, gy_ = Real("zone"), Real("gx"), Real("gy")
m_ = (z / 100 - 1) / 2
prouver("ModeSafe : avec zone_safe >= 100, un regard sur l'écran n'est jamais « hors zone »",
        [z >= 100, z <= 300, gx_ >= 0, gx_ <= 1, gy_ >= 0, gy_ <= 1],
        And(-m_ <= gx_, gx_ <= 1 + m_, -m_ <= gy_, gy_ <= 1 + m_))

print()
nb = {k: sum(1 for _, e_, _ in RESULTATS if e_ == k) for k in ("PROUVÉ", "CONTRE-EXEMPLE", "INCONNU")}
print(nb)
sys.exit(0 if nb["CONTRE-EXEMPLE"] == 0 and nb["INCONNU"] == 0 else 1)
