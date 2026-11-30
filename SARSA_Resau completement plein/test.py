# =============================================================================
#  test.py -- Donner un réseau PLEIN à l'agent SARSA entraîné : il indique quelles antennes DÉSACTIVER (et où).
#             Gain dans [25 ; 27] dB, HPBW dans l'intervalle « best », direction theta0 conservée.
#
#  Usage :
#     python test.py --arch 8 6 10 3 7 --theta0 60 [--show]     réseau donné (antennes des anneaux 1..5, direction visée)
#     python test.py --theta0 60                                réseau COMPLÈTEMENT plein (nombre maximal d'antennes par anneau)
#  Tout est AFFICHÉ dans la console : ancien réseau (toutes les antennes, positions, angles) et nouvelle configuration.
#  Figures enregistrées : avant_apres_reseau.png, diagrammes_avant_apres.png (aucun fichier CSV).
# =============================================================================
import argparse
import os

import numpy as np

import training as T

ap = argparse.ArgumentParser()
ap.add_argument('--arch', type=int, nargs=5, default=None, help="antennes dans les anneaux 1..5 (réseau PLEIN)")
ap.add_argument('--theta0', type=float, default=45.0, help="direction visée (deg, 0..180)")
ap.add_argument('--seed', type=int, default=123)
ap.add_argument('--tag', type=str, default='')
ap.add_argument('--show', action='store_true')
args = ap.parse_args()
suffix = f'_{args.tag}' if args.tag else ''
d = os.path.dirname(os.path.abspath(__file__))
Q = np.load(os.path.join(d, f'q_table{suffix}.npy'))
cfg = np.load(os.path.join(d, f'sarsa_config{suffix}.npz'))
spec = dict(g_lo=float(cfg['g_lo']), g_hi=float(cfg['g_hi']), h_rel=float(cfg['h_rel']), eps_theta=float(cfg['eps_theta']))

import matplotlib
if not args.show:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt


def sarsa_solve(rs):
    """Politique SARSA apprise (gloutonne, sans apprentissage). Renvoie la meilleure configuration admissible rencontrée."""
    r = T.run_episode(T.Env(rs, tabu=True), Q, None, 0.0, 1.0, 0.0, np.random.default_rng(0), learn=False, tie='first')
    return r['ssl_best'], r['removed_best']


# ------------------------------------------------------------------ rapport pour un réseau
def names(rs):
    out, cnt = [], {}
    for e in range(rs.n):
        m = int(rs.ring[e]); cnt[m] = cnt.get(m, 0) + 1
        out.append((m + 1, cnt[m], float(np.rad2deg(rs.phi[e]))))
    return out


def report(rs, removed):
    nm = names(rs)
    new_arch = rs.arch.copy()
    for e in removed:
        new_arch[nm[e][0] - 1] -= 1
    m0, m1 = rs.metrics(()), rs.metrics(removed)
    print("\n" + "=" * 72)
    print(f"Ancien réseau (plein) : {[int(x) for x in rs.arch]} = {rs.n} antennes, theta0 = {rs.theta0:.1f}°")
    print(f"Nouveau réseau        : {[int(x) for x in new_arch]} = {rs.n - len(removed)} antennes actives")
    print(f"SSL  : {m0[1]:.2f} dB -> {m1[1]:.2f} dB   (baisse {m0[1]-m1[1]:.2f} dB)")
    print(f"Gain : {m0[0]:.2f} dB -> {m1[0]:.2f} dB   (fenêtre imposée [{spec['g_lo']} ; {spec['g_hi']}] dB)")
    print(f"HPBW : {m0[2]:.2f}° -> {m1[2]:.2f}°   (intervalle « best » [{rs.h_lo:.2f}° ; {rs.h_hi:.2f}°])")
    print(f"Pic  : {m0[3]:.2f}° -> {m1[3]:.2f}°   (écart à theta0 : {T.delta_theta(m1[3], rs.theta0):.2f}°, tolérance {spec['eps_theta']}°)")
    print("\nANCIEN RÉSEAU : toutes les antennes (position) et NOUVELLE CONFIGURATION (état, action)")
    print(f"{'anneau':>6} {'n°':>3} {'angle (deg)':>12} {'rayon (λ)':>10} {'x (λ)':>8} {'y (λ)':>8}   {'avant':>5} {'après':>6}   action")
    for e in range(rs.n):
        ring, num, ang = nm[e]
        off = e in removed
        print(f"{ring:6d} {num:3d} {ang:12.1f} {rs.a[e]/T.LAMBDA:10.2f} {rs.a[e]*np.cos(rs.phi[e])/T.LAMBDA:8.3f} {rs.a[e]*np.sin(rs.phi[e])/T.LAMBDA:8.3f}   "
              f"{'ON':>5} {'OFF' if off else 'ON':>6}   {'DÉSACTIVER' if off else '-'}")
    print(f"\nRésumé : {len(removed)} antenne(s) à DÉSACTIVER, 0 à ACTIVER (tout le réseau part actif ; une antenne ne peut être"
          f" « à activer » que si elle était éteinte au départ).")
    for e in sorted(removed):
        ring, num, ang = nm[e]
        print(f"   DÉSACTIVER : anneau {ring}, antenne n°{num}, angle {ang:.1f}°")
    print("Par anneau (avant -> après) : " + ", ".join(f"anneau {m+1} : {int(rs.arch[m])} -> {int(new_arch[m])}" for m in range(T.N_RINGS)))
    return new_arch, m0, m1, nm


def plot_one(rs, removed, new_arch, m0, m1, nm):
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    for k, (ttl, rem) in enumerate([("Avant (réseau plein)", set()), ("Après (SARSA)", set(removed))]):
        for m in range(T.N_RINGS):
            ax[k].add_patch(plt.Circle((0, 0), (T.R0 + T.DR * m) / T.LAMBDA, fill=False, color='0.8', lw=0.8))
        for e in range(rs.n):
            x, y = rs.a[e] * np.cos(rs.phi[e]) / T.LAMBDA, rs.a[e] * np.sin(rs.phi[e]) / T.LAMBDA
            ax[k].plot(x, y, 'x' if e in rem else 'o', color='crimson' if e in rem else 'tab:blue', ms=9 if e in rem else 6, mew=2)
        ax[k].set_aspect('equal'); ax[k].set_title(ttl); ax[k].set_xlabel("x / λ"); ax[k].grid(alpha=0.3)
    ax[1].plot([], [], 'o', color='tab:blue', label='active'); ax[1].plot([], [], 'x', color='crimson', label='désactivée'); ax[1].legend(loc='upper right')
    plt.tight_layout(); plt.savefig(os.path.join(d, 'avant_apres_reseau.png'), dpi=150)
    AF0 = rs.AF_full; AF1 = rs.AF_full - rs.E[:, list(removed)].sum(axis=1) if removed else AF0
    dbn = lambda AF: np.maximum(20 * np.log10(np.abs(AF) / np.abs(AF).max() + T.EPS_MACH), -40)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for a_ in ax:
        a_.plot(T.THETA_DEG, dbn(AF0), color='tab:gray', label=f"avant (SSL {m0[1]:.2f} dB, HPBW {m0[2]:.1f}°)")
        a_.plot(T.THETA_DEG, dbn(AF1), color='tab:red', label=f"après (SSL {m1[1]:.2f} dB, HPBW {m1[2]:.1f}°)")
        a_.set_ylim(-40, 3); a_.set_xlabel("θ (deg)"); a_.grid(alpha=0.3)
    ax[0].axvline(rs.theta0, color='k', ls=':', lw=1); ax[0].axvline(180 - rs.theta0, color='k', ls=':', lw=1)
    ax[0].set_xlim(0, 360); ax[0].set_ylabel("dB normalisé"); ax[0].set_title("Diagramme de rayonnement"); ax[0].legend(fontsize=8)
    ax[1].set_xlim(max(0, rs.theta0 - 30), min(180, rs.theta0 + 30)); ax[1].set_title("Zoom autour du lobe principal")
    plt.tight_layout(); plt.savefig(os.path.join(d, 'diagrammes_avant_apres.png'), dpi=150)
    if args.show:
        plt.show()
    plt.close('all')


if args.arch is None:                                   # pas de réseau donné : réseau COMPLÈTEMENT PLEIN (celui de l'entraînement)
    full = np.array(cfg['full_arch']).astype(int) if 'full_arch' in cfg.files else T.max_per_ring(0.5)
    rs = T.Reseau(full, args.theta0, spec)
    print(f"(Aucun --arch donné : réseau complètement plein {[int(x) for x in full]} = {int(full.sum())} antennes. Pour un autre réseau : --arch N1 N2 N3 N4 N5 --theta0 X)")
else:
    rs = T.Reseau(args.arch, args.theta0, spec)
    if not rs.feasible_start():
        raise SystemExit(f"Réseau trop petit : {rs.n} antennes. Un gain de {spec['g_lo']} dB demande au moins {rs.n_lo} antennes actives.")
ssl, removed = sarsa_solve(rs)
if removed is None:
    raise SystemExit("SARSA n'a trouvé aucune configuration admissible pour ce réseau (HPBW ou gain hors cahier des charges).")
new_arch, m0, m1, nm = report(rs, removed)
plot_one(rs, removed, new_arch, m0, m1, nm)
print("\nFigures : avant_apres_reseau.png, diagrammes_avant_apres.png")
