# Explication ligne par ligne de `test.py` (version « réseau complètement plein »)

**Rôle du script (étape 2/2)** : prendre un réseau **plein** (que tu donnes avec `--arch`, ou, par défaut, le **réseau complètement plein de 71 antennes** utilisé à l'entraînement), demander à l'agent SARSA entraîné quelles antennes **désactiver**, puis **afficher** l'ancien réseau, le nouveau réseau, la position et l'angle de chaque antenne, et les diagrammes avant / après.

## L'idée en quelques phrases

- La table Q (`q_table.npy`) n'est **jamais modifiée** ici : `test.py` ne fait que l'**utiliser**.
- L'agent joue **toujours son meilleur choix connu** (politique gloutonne, `ε = 0`, aucune exploration au hasard). Le résultat est donc **reproductible** : même réseau et même `θ0`, même réponse.
- Il n'y a **aucune comparaison avec d'autres méthodes** et aucun fichier CSV : tout s'affiche dans la console, et seules deux images sont enregistrées.
- Au cours de l'épisode, l'agent peut éteindre puis rallumer des antennes. Le script rend la **meilleure configuration respectant le cahier des charges** rencontrée pendant l'épisode.
- **Nouveauté** : sans `--arch`, le script part du **réseau complètement plein** `[1, 8, 14, 21, 27]` (71 antennes) lu dans `sarsa_config.npz`, à la direction `--theta0`.

## Deux façons de l'utiliser

```
python test.py --theta0 60                                  # réseau complètement plein (71 antennes), direction 60°
python test.py --arch 8 6 10 3 7 --theta0 60 --show         # un autre réseau plein, et affichage des figures
```

## Ce qu'on lit en sortie

| Bloc affiché | Contenu |
|---|---|
| Ancien / nouveau réseau | antennes par anneau avant → après et nombre d'antennes actives |
| SSL, gain, HPBW, pic | valeurs avant → après, avec les limites du cahier des charges |
| Tableau de toutes les antennes | anneau, numéro, angle, rayon, x, y, état avant, état après, action |
| Résumé | liste des antennes à **désactiver** (anneau, numéro, **angle**) et décompte par anneau |

Exemple réel (extraits) pour `python test.py --theta0 60` :

```
(Aucun --arch donné : réseau complètement plein [1, 8, 14, 21, 27] = 71 antennes. Pour un autre réseau : --arch N1 N2 N3 N4 N5 --theta0 X)

========================================================================
Ancien réseau (plein) : [1, 8, 14, 21, 27] = 71 antennes, theta0 = 60.0°
Nouveau réseau        : [1, 0, 3, 10, 8] = 22 antennes actives
SSL  : -15.66 dB -> -15.85 dB   (baisse 0.18 dB)
Gain : 37.03 dB -> 26.85 dB   (fenêtre imposée [25.0 ; 27.0] dB)
HPBW : 26.67° -> 28.83°   (intervalle « best » [24.00° ; 29.33°])
Pic  : 120.00° -> 120.00°   (écart à theta0 : 0.00°, tolérance 1.0°)

ANCIEN RÉSEAU : toutes les antennes (position) et NOUVELLE CONFIGURATION (état, action)
anneau  n°  angle (deg)  rayon (λ)    x (λ)    y (λ)   avant  après   action
...
   DÉSACTIVER : anneau 5, antenne n°16, angle 200.0°
   DÉSACTIVER : anneau 5, antenne n°18, angle 226.7°
   DÉSACTIVER : anneau 5, antenne n°21, angle 266.7°
   DÉSACTIVER : anneau 5, antenne n°22, angle 280.0°
   DÉSACTIVER : anneau 5, antenne n°23, angle 293.3°
   DÉSACTIVER : anneau 5, antenne n°25, angle 320.0°
   DÉSACTIVER : anneau 5, antenne n°26, angle 333.3°
   DÉSACTIVER : anneau 5, antenne n°27, angle 346.7°
Par anneau (avant -> après) : anneau 1 : 1 -> 1, anneau 2 : 8 -> 0, anneau 3 : 14 -> 3, anneau 4 : 21 -> 10, anneau 5 : 27 -> 8

Figures : avant_apres_reseau.png, diagrammes_avant_apres.png
```

---

## 1. Imports

```python
import argparse
import os

import numpy as np

import training as T
```
- `argparse` : options de la ligne de commande ; `os` : chemins des fichiers ; `numpy` : calcul ;
- `import training as T` : on **réutilise** le modèle physique, la classe `Reseau` et l'environnement de `training.py`, en les appelant `T.nom`. Il faut donc que **`training.py` (version finale) soit dans le même dossier**. Cet import ne relance pas l'entraînement, car `training.py` ne s'exécute que lorsqu'on le lance directement.

## 2. Les options

```python
ap = argparse.ArgumentParser()
ap.add_argument('--arch', type=int, nargs=5, default=None, help="antennes dans les anneaux 1..5 (réseau PLEIN)")
ap.add_argument('--theta0', type=float, default=45.0, help="direction visée (deg, 0..180)")
ap.add_argument('--seed', type=int, default=123)
ap.add_argument('--tag', type=str, default='')
ap.add_argument('--show', action='store_true')
args = ap.parse_args()
```
- `--arch N1 N2 N3 N4 N5` : le nombre d'antennes des anneaux 1 à 5 du réseau **plein** (`nargs=5` : exactement cinq nombres). **Si on ne le donne pas** (`default=None`), le programme utilise le réseau complètement plein de l'entraînement (voir la section 8) ;
- `--theta0` : la direction visée en degrés (45° par défaut) ;
- `--seed` : option conservée de l'ancienne version (tirage d'un réseau aléatoire) ; elle n'a plus d'effet quand on part du réseau complètement plein ;
- `--tag` : pour utiliser une autre table (`q_table_<tag>.npy` et `sarsa_config_<tag>.npz`) ; `--show` : afficher aussi les figures à l'écran (`store_true` : c'est un simple interrupteur) ;
- `ap.parse_args()` lit ce qui a été tapé.

## 3. Chargement de ce qu'a appris l'agent

```python
suffix = f'_{args.tag}' if args.tag else ''
d = os.path.dirname(os.path.abspath(__file__))
Q = np.load(os.path.join(d, f'q_table{suffix}.npy'))
cfg = np.load(os.path.join(d, f'sarsa_config{suffix}.npz'))
spec = dict(g_lo=float(cfg['g_lo']), g_hi=float(cfg['g_hi']), h_rel=float(cfg['h_rel']), eps_theta=float(cfg['eps_theta']))

import matplotlib
if not args.show:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
```
- `suffix` : le suffixe de fichier selon `--tag` ; `d` : le dossier du script ;
- `Q` : la **table Q** apprise (360 × 6) ;
- `cfg` : la configuration de l'entraînement (fenêtre de gain, intervalle HPBW, tolérance de direction, et aussi `full_arch`, le réseau de départ) ;
- `spec` : le cahier des charges reconstruit à partir de `cfg`. On teste donc avec **exactement les mêmes contraintes** que celles de l'entraînement ;
- `matplotlib` : sans `--show`, on utilise le mode `Agg` qui écrit les images sans ouvrir de fenêtre.

## 4. `sarsa_solve` : l'agent décide

```python
def sarsa_solve(rs):
    """Politique SARSA apprise (gloutonne, sans apprentissage). Renvoie la meilleure configuration admissible rencontrée."""
    r = T.run_episode(T.Env(rs, tabu=True), Q, None, 0.0, 1.0, 0.0, np.random.default_rng(0), learn=False, tie='first')
    return r['ssl_best'], r['removed_best']
```
- `T.Env(rs, tabu=True)` : l'environnement du réseau `rs`, avec le mode **tabu** : l'agent n'a pas le droit de revenir à une configuration déjà visitée (cela évite les boucles « éteindre / rallumer ») ;
- `T.run_episode(...)` joue **un épisode** avec : la table `Q`, `visits = None` (pas de comptage), `alpha = 0` (pas d'apprentissage), `gamma = 1`, **`eps = 0`** (aucune action au hasard : on prend toujours la meilleure note), un générateur fixe, `learn=False` (la table n'est pas modifiée) et `tie='first'` (en cas d'égalité, première action : résultat reproductible) ;
- on renvoie le SSL et la liste des antennes **éteintes** de la meilleure configuration admissible rencontrée (`removed_best`). Si aucune n'a été trouvée, `removed` vaut `None`.

## 5. `names` : repérer chaque antenne

```python
def names(rs):
    out, cnt = [], {}
    for e in range(rs.n):
        m = int(rs.ring[e]); cnt[m] = cnt.get(m, 0) + 1
        out.append((m + 1, cnt[m], float(np.rad2deg(rs.phi[e]))))
    return out
```
Pour chaque antenne (numérotée globalement 0, 1, 2, ... anneau par anneau) on calcule une identité lisible :
- `m` : son anneau (0 à 4) ; `cnt[m]` : combien d'antennes de cet anneau ont déjà été vues, donc **son numéro dans l'anneau** (1, 2, 3, ...) ;
- on stocke le triplet `(anneau de 1 à 5, numéro dans l'anneau, angle en degrés)` ; l'angle vient de `rs.phi` converti en degrés (`np.rad2deg`).

C'est ce qui permet d'écrire « anneau 3, antenne n°5, angle 144° » au lieu d'un simple numéro global.

## 6. `report` : tout afficher dans la console

```python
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
```
- `nm` : l'identité (anneau, numéro, angle) de chaque antenne ;
- `new_arch` : la nouvelle architecture : on part de l'ancienne, et pour **chaque antenne éteinte** on retire 1 dans son anneau (`nm[e][0] − 1` est l'indice de l'anneau) ;
- `m0`, `m1` : les mesures du réseau **plein** (`metrics(())`, aucune antenne éteinte) et de la **configuration finale** (`metrics(removed)`). Chacune est `(gain, SSL, HPBW, pic)` ;
- les `print` affichent :
  - l'**ancien réseau** (antennes par anneau, total, `θ0`) et le **nouveau** ;
  - le **SSL** avant → après. La « baisse » est `SSL_avant − SSL_après` : elle est **positive** quand le SSL devient plus négatif, donc **meilleur** (ex. `−6,24 → −10,59 dB` = baisse de 4,35 dB) ;
  - le **gain**, avec la fenêtre imposée ; le **HPBW**, avec l'intervalle « best » `[h_lo ; h_hi]` ; la **direction du pic**, l'écart à `θ0` et la tolérance.

```python
    print("\nANCIEN RÉSEAU : toutes les antennes (position) et NOUVELLE CONFIGURATION (état, action)")
    print(f"{'anneau':>6} {'n°':>3} {'angle (deg)':>12} {'rayon (λ)':>10} {'x (λ)':>8} {'y (λ)':>8}   {'avant':>5} {'après':>6}   action")
    for e in range(rs.n):
        ring, num, ang = nm[e]
        off = e in removed
        print(f"{ring:6d} {num:3d} {ang:12.1f} {rs.a[e]/T.LAMBDA:10.2f} {rs.a[e]*np.cos(rs.phi[e])/T.LAMBDA:8.3f} {rs.a[e]*np.sin(rs.phi[e])/T.LAMBDA:8.3f}   "
              f"{'ON':>5} {'OFF' if off else 'ON':>6}   {'DÉSACTIVER' if off else '-'}")
```
**Le tableau des antennes**, une ligne par antenne de l'**ancien** réseau :
- `anneau`, `n°` : où elle est ; `angle (deg)` : sa position angulaire (`rs.phi`) ;
- `rayon (λ)` : `rs.a[e] / T.LAMBDA` (le rayon en longueurs d'onde) ;
- `x (λ)`, `y (λ)` : ses coordonnées `r·cos(φ)` et `r·sin(φ)`, aussi en longueurs d'onde ;
- `avant` : toujours **ON**, puisque le réseau de départ est plein ;
- `après` : **OFF** si l'antenne est dans `removed`, sinon ON ;
- `action` : **DÉSACTIVER** pour les antennes éteintes, `-` pour les autres.

```python
    print(f"\nRésumé : {len(removed)} antenne(s) à DÉSACTIVER, 0 à ACTIVER (tout le réseau part actif ; une antenne ne peut être"
          f" « à activer » que si elle était éteinte au départ).")
    for e in sorted(removed):
        ring, num, ang = nm[e]
        print(f"   DÉSACTIVER : anneau {ring}, antenne n°{num}, angle {ang:.1f}°")
    print("Par anneau (avant -> après) : " + ", ".join(f"anneau {m+1} : {int(rs.arch[m])} -> {int(new_arch[m])}" for m in range(T.N_RINGS)))
    return new_arch, m0, m1, nm
```
- le résumé indique combien d'antennes il faut **désactiver**. Il y a **0 antenne à activer**, car tout le réseau part actif : une antenne n'est « à activer » que si elle était éteinte au départ. (L'agent peut en rallumer pendant sa recherche, mais le résultat final se décrit toujours comme un ensemble d'antennes à éteindre.) ;
- puis la liste des antennes à désactiver, **chacune avec son anneau, son numéro et son angle** ;
- enfin le décompte **par anneau**, avant → après ;
- la fonction renvoie ce qu'il faut pour tracer les figures.

## 7. `plot_one` : les figures

```python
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
```
**Figure 1, `avant_apres_reseau.png`** : le plan du réseau, avant (gauche) et après (droite).
- on boucle sur deux cas : « Avant » (`set()` : aucune antenne éteinte) et « Après » (`removed`) ;
- `plt.Circle` trace les 5 anneaux en gris clair (rayons `R0 + DR·m`, en λ) ;
- chaque antenne est dessinée à son point `(x, y)` : **point bleu** si active, **croix rouge** si désactivée ;
- `set_aspect('equal')` garde des cercles ronds ; la légende « active / désactivée » est ajoutée à droite ; `savefig` écrit le fichier.

```python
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
```
**Figure 2, `diagrammes_avant_apres.png`** : le diagramme de rayonnement.
- `AF0` : le diagramme du réseau plein ; `AF1` : celui sans les antennes éteintes (on retire leurs colonnes de `E`) ;
- `dbn` : conversion en dB normalisé (maximum = 0 dB, plancher −40 dB) ;
- deux panneaux : à gauche le diagramme complet (0° à 360°), avec des pointillés verticaux à `θ0` et `180° − θ0` (les deux lobes principaux attendus) ; à droite un **zoom** de ±30° autour du lobe principal ;
- courbe grise = **avant**, courbe rouge = **après**, avec le SSL et le HPBW dans la légende ;
- avec `--show`, les figures s'ouvrent à l'écran ; `plt.close('all')` libère la mémoire.

## 8. Le programme principal

```python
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
```
- **sans `--arch`** : on lit `full_arch` dans `sarsa_config.npz` (le réseau de départ de l'entraînement, `[1, 8, 14, 21, 27]`) ; si cette entrée manque (ancienne configuration), on la recalcule avec `T.max_per_ring(0.5)`. On construit `T.Reseau(full, args.theta0, spec)` et on prévient l'utilisateur ;
- **avec `--arch`** : on construit le réseau demandé avec `T.Reseau(args.arch, args.theta0, spec)` ; s'il a moins de 18 antennes, on s'arrête avec un message (impossible d'atteindre 25 dB) ;
- `sarsa_solve(rs)` : l'agent décide ;
- si `removed is None` : aucune configuration admissible n'a été trouvée ; on le dit et on s'arrête (cela peut arriver sur de très grands réseaux) ;
- sinon `report(...)` affiche tout, `plot_one(...)` écrit les deux images, puis le programme indique leurs noms.

---

## Résumé du flux

```
q_table.npy + sarsa_config.npz  (relus, jamais modifiés)
        |
        v
réseau plein : celui de sarsa_config.npz (71 antennes), ou --arch N1..N5 ; direction --theta0   ->  T.Reseau
        |
        v
sarsa_solve : un épisode glouton (eps = 0, tabu)  ->  antennes éteintes de la meilleure config admissible
        |
        v
report : ancien réseau, nouveau réseau, tableau des antennes (positions, angles, ON/OFF), résumé
plot_one : avant_apres_reseau.png + diagrammes_avant_apres.png
```

## Comment lire les résultats

- **Quelles antennes éteindre ?** le résumé « DÉSACTIVER : anneau a, antenne n°k, angle θ° » et la colonne `action` du tableau. Pour le réseau de 71 antennes, il y en a **au moins 49**.
- **Où sont les antennes ?** colonnes `angle`, `rayon`, `x`, `y` : les antennes **ne bougent pas**, on en éteint seulement certaines.
- **Le SSL est-il meilleur ?** il doit devenir **plus négatif**. La ligne « baisse » est alors positive. **Attention** : avec 22 antennes seulement (fenêtre de gain), la baisse peut être faible, voire négative selon `θ0` (de −1,7 à +5,5 dB mesurés ; 0,18 dB pour `θ0 = 60°`). Ce n'est pas un bug : le réseau plein de 71 antennes a déjà un SSL de −15,66 dB.
- **La configuration est-elle valide ?** le gain doit être dans `[25 ; 27]` dB, le HPBW dans l'intervalle « best », et l'écart de direction ≤ 1°. Ces trois points sont écrits sur les lignes Gain, HPBW et Pic.
- **Message d'échec** : si l'agent ne trouve aucune configuration admissible, le programme le dit au lieu d'inventer un résultat.
