# Explication ligne par ligne de `training.py` (version « réseau complètement plein »)

**Rôle du script (étape 1/2)** : entraîner un agent **SARSA** qui apprend à désactiver (et réactiver) des antennes d'un réseau circulaire à 5 anneaux, en partant d'un réseau **complètement plein de 71 antennes** (aucune antenne ne peut être ajoutée dans aucun anneau), afin de **minimiser le SSL** (le niveau du plus haut lobe secondaire) tout en respectant le cahier des charges. Le résultat est une table, `q_table.npy`, que `test.py` utilise ensuite.

## L'idée en quelques phrases

- **Il n'y a aucun jeu de données.** À chaque « épisode », le script prend **toujours le même réseau plein** (71 antennes : `[1, 8, 14, 21, 27]`) avec une **direction visée `θ0`** tirée dans une grille (5°, 10°, …, 175°, soit 35 valeurs), et laisse l'agent jouer dessus.
- À chaque pas, l'agent choisit **une action** (par exemple « désactiver l'antenne qui donne le SSL le plus bas ») ; le simulateur applique l'action, recalcule le diagramme et renvoie une **récompense** : la baisse du SSL, **moins 1** si le HPBW est sorti de son intervalle.
- L'agent garde dans un tableau, la **table Q**, une note pour chaque couple (situation, action). Après chaque pas il corrige cette note (règle SARSA). Au fil de 3 000 épisodes, les notes deviennent plus justes.
- Au début l'agent explore beaucoup (actions au hasard) ; à la fin il exploite surtout ce qu'il a appris.
- Il faut retirer **au moins 49 antennes** (71 → 22 au plus) : un épisode dure environ 50 pas.

## Ce qui a changé par rapport à l'ancienne version

| Avant | Maintenant |
|---|---|
| Réseau plein **tiré au hasard** à chaque épisode (1 à 10 antennes par anneau) | **Un seul réseau complètement plein** `[1, 8, 14, 21, 27]` (fonction `max_per_ring`) |
| `θ0` tiré uniformément dans [5°, 175°] | `θ0` tiré dans une **grille** de 35 valeurs ; un objet `Reseau` par valeur, réutilisé (entraînement bien plus rapide) |
| Récompense = baisse du SSL (+ pénalité finale) | + **pénalité de 1 par pas** passé avec un HPBW hors intervalle (`--hpbw_pen 1.0`) |
| 15 000 épisodes, ≈ 9 min | **3 000 épisodes, ≈ 15 min** (les épisodes sont plus longs : ≈ 50 pas) |
| Pas de reprise | `--max_seconds` et `--resume` : on peut interrompre puis reprendre |
| Ancien mode conservé | `--random_arch` redonne l'ancien comportement (réseaux aléatoires) |

## Le cahier des charges

| Contrainte | Valeur | Comment elle est traitée |
|---|---|---|
| Gain | entre 25 et 27 dB, soit **18 à 22 antennes actives** (`G = 20·log10(N)`) | **contrainte dure** : les actions interdites ne sont pas proposées |
| HPBW | entre `0,9·H_ref` et `1,1·H_ref` (`H_ref` = HPBW du réseau plein) | contrainte douce : **pénalité** si la configuration finale est hors intervalle (et 1 par pas hors intervalle) |
| Direction du lobe principal | écart à `θ0` ≤ 1° | contrainte douce : **pénalité** |
| Objectif | SSL le plus bas possible (plus négatif = mieux) | c'est la **récompense** |

> Remarque : la fenêtre de gain « 25 à 27 dB » est notre interprétation de ta demande « entre −25 dB et −27 dB » ; elle se change avec `--g_lo` et `--g_hi`.

## Vocabulaire

| Mot | Sens dans ce script |
|---|---|
| **configuration** | l'ensemble des antennes **éteintes** (`removed`) |
| **état / observation** | un résumé de la situation, codé par **un entier de 0 à 359** |
| **action** | un **critère** de choix (6 possibles) ; il désigne l'antenne à changer |
| **épisode** | une partie : du réseau plein jusqu'à `STOP` ou jusqu'au nombre maximal de pas |
| **admissible** | gain, HPBW et direction respectent le cahier des charges |
| **table Q** | tableau 360 × 6 : la note de chaque action dans chaque observation |
| **réseau complètement plein** | réseau où l'on ne peut plus ajouter d'antenne : deux voisines d'un anneau seraient plus proches que `d_min = 0,5 λ` |

---

## 1. Imports

```python
import argparse
import os
import time

import numpy as np
import scipy.io
from scipy.signal import find_peaks
```
- `argparse` : lire les options écrites dans la ligne de commande (`--episodes 3000`...) ;
- `os` : construire les chemins des fichiers de sortie ; `time` : mesurer la durée ;
- `numpy` (nommé `np`) : calcul sur des tableaux et des nombres complexes ;
- `scipy.io` : écrire un fichier `.mat` pour MATLAB ;
- `find_peaks` : trouver les « bosses » (lobes) d'une courbe.

## 2. Constantes physiques

```python
C0 = 3e8
F0 = 2.45e9
LAMBDA = C0 / F0
K_WAVE = 2 * np.pi / LAMBDA
R0 = 0.2 * LAMBDA            # rayon de l'anneau 1
DR = 0.5 * LAMBDA            # pas entre anneaux
THETA = np.linspace(0, 2 * np.pi, 1000)
THETA_DEG = np.rad2deg(THETA)
EPS_MACH = np.finfo(float).eps
N_RINGS = 5
```
- `C0` : vitesse de la lumière (m/s) ; `F0` : fréquence 2,45 GHz ; `LAMBDA` : longueur d'onde `c/f` (environ 12,2 cm) ;
- `K_WAVE = 2π/λ` : le nombre d'onde, qui transforme une distance en phase ;
- `R0 = 0,2λ` : rayon de l'anneau 1 ; `DR = 0,5λ` : écart entre deux anneaux. Les rayons sont donc 0,2λ, 0,7λ, 1,2λ, 1,7λ, 2,2λ ;
- `THETA` : 1000 angles de 0 à 2π où l'on calcule le diagramme de rayonnement ; `THETA_DEG` : les mêmes en degrés ;
- `EPS_MACH` : le plus petit nombre positif de l'ordinateur. On l'ajoute dans les `log10` pour ne jamais calculer `log10(0)` ;
- `N_RINGS = 5` : nombre d'anneaux.

## 3. Les actions et les observations

```python
# --- 6 actions (chaque action = un CRITÈRE de choix de l'antenne à changer) + STOP
OFF_SSL, OFF_SAFE, OFF_HPBW, ON_SSL, ON_HPBW, STOP = 0, 1, 2, 3, 4, 5
N_ACTIONS = 6
ACTION_NAMES = ['DÉSACTIVER (SSL min.)', 'DÉSACTIVER (SSL min., HPBW ok)', 'DÉSACTIVER (HPBW le plus proche)',
                'RÉACTIVER (SSL min.)', 'RÉACTIVER (HPBW le plus proche)', 'STOP']
# --- Observation : niveau de réduction (6) x statut HPBW (4) x amélioration déjà obtenue (5) x meilleure baisse offerte (3)
N_OBS = 6 * 4 * 5 * 3
```
- Les 6 actions sont numérotées 0 à 5 : `OFF_SSL` (0), `OFF_SAFE` (1), `OFF_HPBW` (2), `ON_SSL` (3), `ON_HPBW` (4), `STOP` (5).
- **Important** : une action n'est **pas** « éteindre l'antenne n°12 ». C'est un **critère** : « éteindre l'antenne qui donne le SSL le plus bas », « ... en gardant le HPBW dans l'intervalle », « ... qui rapproche le plus le HPBW de `H_ref` », ou la même chose pour **rallumer** une antenne, ou `STOP`. C'est ce qui permet d'utiliser la même table Q pour **n'importe quel réseau**, quel que soit son nombre d'antennes.
- `ACTION_NAMES` : les noms lisibles (pour l'affichage).
- `N_OBS = 6 × 4 × 5 × 3 = 360` : l'observation est un résumé de la situation en quatre morceaux (voir la section 7) ; 360 situations possibles, donc la table Q a 360 lignes et 6 colonnes.

## 4. Bannière

```python
def clear_console():
    print("\n" + "=" * 80 + "\n" + " " * 30 + "NOUVELLE EXÉCUTION\n" + "=" * 80 + "\n")
```
Affiche la séparation « NOUVELLE EXÉCUTION » pour distinguer les lancements dans la console.

## 5. Modèle physique

Cette partie calcule ce que fait un réseau d'antennes : son **diagramme de rayonnement** et ses mesures (gain, SSL, HPBW, direction).

### 5.1 `layout` : où sont les antennes

```python
def layout(arch):
    a, phi, ring = [], [], []
    for m, N in enumerate(arch):
        N = int(N)
        for n in range(N):
            a.append(R0 + DR * m)
            phi.append(2 * np.pi * n / N)
            ring.append(m)
    return np.array(a), np.array(phi), np.array(ring)
```
- `arch` : la liste des 5 nombres d'antennes par anneau, par exemple `[8, 6, 10, 3, 7]` ;
- `a`, `phi`, `ring` : trois listes qui recevront, pour **chaque antenne**, son rayon, son angle et son numéro d'anneau ;
- pour chaque anneau `m` (0 à 4) qui contient `N` antennes, pour chaque antenne `n` : le rayon est `R0 + DR·m`, l'angle est `2π·n/N` (les antennes d'un anneau sont **régulièrement espacées**), et on note le numéro d'anneau ;
- on renvoie les trois tableaux numpy. Les antennes sont rangées anneau 1 d'abord, puis anneau 2, etc. ; le numéro d'une antenne dans cette liste est son **numéro global** (0, 1, 2, ...).

### 5.2 `contributions` : l'onde envoyée par chaque antenne

```python
def contributions(a, phi, theta0_deg):
    th0 = np.deg2rad(theta0_deg)
    phase = K_WAVE * a[None, :] * (np.sin(THETA)[:, None] * np.cos(0 - phi)[None, :]
                                   - np.sin(th0) * np.cos(0 - phi)[None, :])
    return np.exp(1j * phase)
```
- `th0` : la direction visée convertie en radians ;
- `phase` : pour chaque angle `θ` (1000 lignes) et chaque antenne (colonnes), la phase `k·a·(sin θ − sin θ0)·cos(φ)`. Le terme en `sin θ` vient de la **différence de chemin** de l'onde ; le terme en `sin θ0` est la **phase d'alimentation** qui fait pointer le lobe principal vers `θ0` ;
- `np.exp(1j·phase)` : l'onde (un nombre complexe de module 1) envoyée par chaque antenne. On obtient une matrice `E` de 1000 lignes (angles) et N colonnes (antennes).

**Idée clé** : le diagramme du réseau (appelé *facteur de réseau*, `AF`) est la **somme des colonnes** de `E`. Éteindre une antenne revient simplement à **retirer sa colonne** de la somme : c'est très rapide.

### 5.3 `metrics_from_AF` : gain, SSL, HPBW et direction

```python
def metrics_from_AF(AF):
    """(gain dB non normalisé, SSL dB, HPBW deg, direction du maximum deg)."""
    mag = np.abs(AF)
    mx = mag.max()
    n = mag / (mx + EPS_MACH)
    dB = 20 * np.log10(n + EPS_MACH)
    dB[dB < -40] = -40
    gain = 20 * np.log10(mx + EPS_MACH)
    half = dB.max() - 3
    ext = np.concatenate((dB, dB, dB))
    th_ext = np.concatenate((THETA_DEG - 360, THETA_DEG, THETA_DEG + 360))
    imax = np.argmax(dB) + len(THETA_DEG)
    left = np.where(ext[:imax] <= half)[0]
    right = np.where(ext[imax:] <= half)[0]
    hpbw = 180.0 if (len(left) == 0 or len(right) == 0) else th_ext[right[0] + imax] - th_ext[left[-1]]
    pk, _ = find_peaks(n, distance=5)
    pv = n[pk]
    if len(pv) == 0:
        ssl = 0.0
    else:
        sp = np.sort(pv)[::-1]
        main = np.where(20 * np.log10(sp + EPS_MACH) >= 20 * np.log10(sp[0] + EPS_MACH) - 1)[0]
        side = np.setdiff1d(np.arange(len(sp)), main)
        ssl = 20 * np.log10(sp[side[0]] + EPS_MACH) if len(side) else 0.0
    return gain, ssl, hpbw, THETA_DEG[int(np.argmax(dB))]
```
- `mag` : module de `AF` (la force du signal dans chaque direction) ; `mx` : son maximum (le lobe principal) ;
- `n` : le diagramme **normalisé** (maximum = 1) ; `dB` : le même en dB (maximum = 0 dB) ; les valeurs sous −40 dB sont ramenées à −40 dB ;
- `gain = 20·log10(mx)` : le gain **non normalisé**. Avec N antennes actives, `mx = N` au mieux, donc `gain = 20·log10(N)` ;
- **HPBW** (largeur du faisceau à −3 dB) : `half` est le niveau « maximum − 3 dB ». On colle le diagramme trois fois (`ext`, avec les angles décalés de ±360°) pour qu'un lobe qui traverse 0°/360° soit bien traité. `left` et `right` sont les points sous −3 dB à gauche et à droite du pic ; le HPBW est la distance entre le premier point à droite et le dernier à gauche (180° si le lobe n'est pas délimité) ;
- **SSL** : `find_peaks` repère les lobes (maxima locaux) ; `pv` donne leurs hauteurs ; `sp` les trie du plus grand au plus petit. `main` regroupe les lobes situés à moins de 1 dB du maximum : ce sont les **lobes principaux** (il y en a deux, à `θ0` et `180° − θ0`). `side` contient tous les autres : les **lobes secondaires**. Le **SSL** est la hauteur du plus haut d'entre eux, en dB (0 s'il n'y en a pas) ;
- on renvoie `(gain, SSL, HPBW, angle du maximum)`.

### 5.4 `delta_theta` : l'erreur de direction

```python
def delta_theta(peak_deg, theta0_deg):
    """Écart de direction (deux lobes principaux symétriques : theta0 et 180 - theta0)."""
    return min(abs(peak_deg - theta0_deg), abs(peak_deg - (180.0 - theta0_deg)))
```
Le réseau a deux lobes principaux symétriques (`θ0` et `180° − θ0`). L'écart de direction est donc le **plus petit** des deux écarts entre l'angle du pic obtenu et ces deux directions.

## 6. La classe `Reseau` : un réseau et ses contraintes

Elle regroupe tout ce qui concerne **un** réseau plein : ses antennes, son diagramme de référence et les limites à respecter.

```python
DEFAULT_SPEC = dict(g_lo=25.0, g_hi=27.0, h_rel=0.10, eps_theta=1.0)
```
Le cahier des charges par défaut : gain 25 à 27 dB, demi-largeur de l'intervalle HPBW 10 %, tolérance de direction 1°.

```python
class Reseau:
    """Réseau plein + cahier des charges (spec). La liste `removed` (antennes éteintes) décrit une configuration."""

    def __init__(self, arch, theta0_deg, spec=DEFAULT_SPEC):
        self.arch = np.array(arch).astype(int)
        self.theta0 = float(theta0_deg)
        self.spec = spec
        self.a, self.phi, self.ring = layout(self.arch)
        self.n = len(self.a)
        self.E = contributions(self.a, self.phi, self.theta0)
        self.AF_full = self.E.sum(axis=1)
        self.ref = metrics_from_AF(self.AF_full)                          # (G, SSL, HPBW, pic) du réseau plein
        self.h_lo = (1 - spec['h_rel']) * self.ref[2]
        self.h_hi = (1 + spec['h_rel']) * self.ref[2]
        self.n_lo = int(np.ceil(10 ** (spec['g_lo'] / 20) - 1e-9))        # 25 dB -> 18 antennes
        self.n_hi = int(np.floor(10 ** (spec['g_hi'] / 20) + 1e-9))       # 27 dB -> 22 antennes
        self.cache = {}
```
- `__init__` : construit le réseau à partir de `arch` (antennes par anneau), `theta0` et du cahier des charges `spec` ;
- `self.a`, `self.phi`, `self.ring` : positions des antennes (fonction `layout`) ; `self.n` : nombre total d'antennes ;
- `self.E` : la matrice des ondes (fonction `contributions`) ; `self.AF_full` : le diagramme du réseau **plein** (somme des colonnes) ;
- `self.ref` : les mesures du réseau plein `(gain, SSL, HPBW, pic)`. Tout le reste est comparé à cette référence ;
- `h_lo`, `h_hi` : les bornes de l'intervalle HPBW, `0,9·H_ref` et `1,1·H_ref` ;
- `n_lo` : le nombre minimal d'antennes actives pour 25 dB. `10^(25/20) ≈ 17,8`, arrondi **vers le haut** : **18** ; `n_hi` : le nombre maximal pour 27 dB, `10^(27/20) ≈ 22,4`, arrondi **vers le bas** : **22** ;
- `self.cache` : un dictionnaire pour ne pas recalculer deux fois la même configuration.

```python
    def metrics(self, removed):
        key = frozenset(removed)
        if key not in self.cache:
            AF = self.AF_full - self.E[:, list(key)].sum(axis=1) if key else self.AF_full
            self.cache[key] = metrics_from_AF(AF)
        return self.cache[key]
```
`metrics(removed)` renvoie les mesures d'une configuration (l'ensemble `removed` des antennes éteintes) :
- la clé `frozenset(removed)` ne dépend pas de l'ordre ; si le résultat est déjà dans le cache, on le renvoie ;
- sinon, on calcule le diagramme **sans recalculer les ondes** : `AF_full − (somme des colonnes des antennes éteintes)`, puis `metrics_from_AF`, et on mémorise le résultat. C'est ce qui rend le calcul très rapide (environ 0,15 ms).

```python
    def hpbw_ok(self, m):
        return self.h_lo <= m[2] <= self.h_hi

    def admissible(self, m):
        """Configuration finale admissible : gain dans la fenêtre, HPBW dans l'intervalle, theta0 respecté."""
        return (self.spec['g_lo'] - 1e-9 <= m[0] <= self.spec['g_hi'] + 1e-9 and self.hpbw_ok(m)
                and delta_theta(m[3], self.theta0) <= self.spec['eps_theta'])

    def feasible_start(self):
        return self.n >= self.n_lo
```
- `hpbw_ok(m)` : vrai si le HPBW `m[2]` est dans l'intervalle `[h_lo ; h_hi]` ;
- `admissible(m)` : vrai si **les trois** conditions sont respectées : gain dans [25 ; 27] dB (avec une toute petite tolérance numérique), HPBW dans l'intervalle, et direction à ≤ 1° de `θ0` ;
- `feasible_start()` : le réseau plein a-t-il au moins 18 antennes ? Sinon on ne pourra jamais atteindre 25 dB.

## 7. La classe `Env` : l'environnement (le « jeu »)

Un épisode = une partie. On part du réseau plein, on change une antenne à chaque pas, jusqu'à `STOP`.

### 7.1 Création et remise à zéro

```python
class Env:
    """Un épisode : on part du réseau PLEIN et on change l'état d'antennes jusqu'à STOP."""

    def __init__(self, reseau, step_cost=0.0, penalty=5.0, extra_steps=10, tabu=False, hpbw_pen=0.0):
        self.rs = reseau
        self.tabu = tabu                                           # test : interdit de revenir sur une configuration déjà visitée
        self.step_cost = step_cost
        self.hpbw_pen = hpbw_pen                                   # pénalité par pas passé hors de l'intervalle HPBW (aide l'agent à apprendre vite)
        self.penalty = penalty
        self.max_steps = max(12, (reseau.n - reseau.n_hi) + extra_steps)
        self.reset()

    def reset(self):
        self.removed = set()
        self.seen = {frozenset()}
        self.steps = 0
        self.best_ssl, self.best_removed = np.inf, None
        self._refresh()
        return self.observation()

    @property
    def n_act(self):
        return self.rs.n - len(self.removed)
```
- paramètres : `step_cost` (coût par pas, 0 par défaut), `penalty` (pénalité si la fin n'est pas admissible, 5), `extra_steps` (marge de pas, 10), `tabu` (voir 7.4), **`hpbw_pen`** (pénalité par pas passé hors de l'intervalle HPBW : 0 par défaut, **1,0 utilisé pour l'entraînement final**) ;
- `max_steps = max(12, (n − 22) + 10)` : nombre maximal de pas = les antennes à retirer pour passer sous 22, plus 10 pas de marge pour corriger. Pour 71 antennes : **59 pas** ;
- `reset()` : remet tout à zéro : aucune antenne éteinte (`removed` vide), `seen` (configurations déjà visitées), compteur de pas, et `best_ssl`/`best_removed` : la **meilleure configuration admissible vue** dans l'épisode (au début, aucune : SSL = +∞) ;
- `n_act` : le nombre d'antennes actives.

### 7.2 `_refresh` : mise à jour après chaque changement

```python
    def _refresh(self):
        rs = self.rs
        self.cur = rs.metrics(self.removed)
        if rs.admissible(self.cur) and self.cur[1] < self.best_ssl:
            self.best_ssl, self.best_removed = self.cur[1], tuple(sorted(self.removed))
        self.off = []                                              # (SSL, |HPBW - H_ref|, HPBW ok, élément)
        if self.n_act - 1 >= rs.n_lo:
            for e in range(rs.n):
                if e not in self.removed:
                    m = rs.metrics(self.removed | {e})
                    self.off.append((m[1], abs(m[2] - rs.ref[2]), rs.hpbw_ok(m), e))
        self.on = []
        if self.removed and self.n_act + 1 <= rs.n_hi:
            for e in self.removed:
                m = rs.metrics(self.removed - {e})
                self.on.append((m[1], abs(m[2] - rs.ref[2]), rs.hpbw_ok(m), e))
        # choix de l'antenne pour chaque action
        self.choice = {}
        if self.off:
            self.choice[OFF_SSL] = min(self.off)[3]
            safe = [c for c in self.off if c[2]]
            if safe:
                self.choice[OFF_SAFE] = min(safe)[3]
            self.choice[OFF_HPBW] = min(self.off, key=lambda c: (c[1], c[0]))[3]
        if self.on:
            self.choice[ON_SSL] = min(self.on)[3]
            self.choice[ON_HPBW] = min(self.on, key=lambda c: (c[1], c[0]))[3]
```
- `self.cur` : les mesures de la configuration courante ;
- si elle est **admissible** et a un SSL plus bas que la meilleure vue, elle devient la nouvelle meilleure (`best_ssl`, `best_removed`). **C'est cette meilleure configuration admissible qui sera rendue à la fin**, même si l'agent continue ensuite ;
- `self.off` : la liste des **retraits possibles** (autorisés seulement si, après retrait, il reste au moins 18 antennes). Pour chaque antenne encore active `e`, le simulateur calcule la configuration obtenue et note `(SSL, écart du HPBW à H_ref, HPBW ok ?, e)`. C'est un **coup d'avance** fait par le simulateur ;
- `self.on` : la liste des **réactivations possibles** (s'il y a des antennes éteintes et si on reste à 22 au plus), même format ;
- `self.choice` : pour **chaque action**, l'antenne qu'elle désignerait :
  - `OFF_SSL` : le retrait qui donne le SSL le plus bas ; `OFF_SAFE` : idem, mais seulement parmi ceux dont le HPBW reste dans l'intervalle ; `OFF_HPBW` : celui qui rapproche le plus le HPBW de `H_ref` ;
  - `ON_SSL`, `ON_HPBW` : mêmes critères pour **rallumer** une antenne éteinte.
  Si une liste est vide, l'action correspondante n'existe pas.

### 7.3 `observation` : résumer la situation en un entier

```python
    def observation(self):
        rs = self.rs
        forced = self.n_act - rs.n_hi
        if forced > 6: lv = 0
        elif forced >= 3: lv = 1
        elif forced >= 1: lv = 2
        elif self.n_act >= rs.n_hi - 1 or self.n_act > rs.n_lo + 2: lv = 3
        elif self.n_act > rs.n_lo: lv = 4
        else: lv = 5
        h = self.cur[2]
        hs = 0 if h < rs.h_lo else (1 if h <= rs.ref[2] else (2 if h <= rs.h_hi else 3))
        cum = rs.ref[1] - self.cur[1]
        qc = 0 if cum <= 0 else (1 if cum < 3 else (2 if cum < 6 else (3 if cum < 9 else 4)))
        key = OFF_SAFE if OFF_SAFE in self.choice else OFF_SSL
        if key in self.choice:
            m = rs.metrics(self.removed | {self.choice[key]})
            d = self.cur[1] - m[1]
        else:
            d = 0.0
        bd = 0 if d <= 0 else (1 if d < 1 else 2)
        return ((lv * 4 + hs) * 5 + qc) * 3 + bd
```
L'agent ne voit pas le réseau, il voit **quatre nombres** qui le résument :
- `lv` (6 niveaux) : où en est-on côté nombre d'antennes ? `forced` = combien d'antennes dépassent encore 22. Plus de 6 : niveau 0 ; de 3 à 6 : 1 ; de 1 à 2 : 2 ; en haut de la fenêtre : 3 ; en bas de la fenêtre mais pas à 18 : 4 ; exactement 18 : 5 ;
- `hs` (4 niveaux) : le HPBW est-il trop petit (0), entre `0,9·H_ref` et `H_ref` (1), entre `H_ref` et `1,1·H_ref` (2), ou trop grand (3) ?
- `qc` (5 niveaux) : combien de SSL a-t-on déjà gagné ? `cum = SSL_ref − SSL_courant` : ≤ 0, < 3, < 6, < 9, ou ≥ 9 dB ;
- `bd` (3 niveaux) : de combien le meilleur prochain retrait ferait-il encore baisser le SSL ? (retrait « sûr » s'il existe, sinon retrait SSL) : ≤ 0, < 1, ou ≥ 1 dB ;
- la dernière ligne combine les quatre nombres en **un seul entier entre 0 et 359** (comme un nombre écrit avec des chiffres de bases différentes) : c'est la **ligne de la table Q** à consulter.

### 7.4 `valid_actions` : les actions permises

```python
    def valid_actions(self):
        acts = [a for a in (OFF_SSL, OFF_SAFE, OFF_HPBW, ON_SSL, ON_HPBW) if a in self.choice]
        if self.tabu:
            def nxt(a):
                e = self.choice[a]
                return frozenset(self.removed - {e}) if a in (ON_SSL, ON_HPBW) else frozenset(self.removed | {e})
            free = [a for a in acts if nxt(a) not in self.seen]
            acts = free
        if self.n_act <= self.rs.n_hi:
            acts.append(STOP)                                       # STOP seulement si le gain est dans la fenêtre
        return acts
```
- on part des actions qui désignent une antenne (`choice`) ;
- **mode tabu** (utilisé par `test.py`) : on retire les actions qui ramèneraient à une configuration **déjà visitée**, pour éviter que l'agent tourne en rond (éteindre puis rallumer la même antenne) ;
- `STOP` n'est permis que si `N ≤ 22` : on ne peut **pas** s'arrêter avec trop d'antennes. C'est ainsi que la contrainte de **gain** est une contrainte dure.

### 7.5 `step` : jouer une action et obtenir la récompense

```python
    def step(self, action):
        """Récompense = baisse de SSL (dB) - petit coût ; pénalité terminale si la configuration finale n'est pas admissible."""
        rs = self.rs
        before = self.cur[1]
        if action == STOP:
            r = 0.0 if rs.admissible(self.cur) else -self.penalty
            return r, True, 'stop'
        e = self.choice[action]
        if action in (ON_SSL, ON_HPBW):
            self.removed.remove(e)
        else:
            self.removed.add(e)
        self.steps += 1
        self.seen.add(frozenset(self.removed))
        self._refresh()
        r = (before - self.cur[1]) - self.step_cost
        if self.hpbw_pen and not rs.hpbw_ok(self.cur):
            r -= self.hpbw_pen
        if self.steps >= self.max_steps:
            if not rs.admissible(self.cur):
                r -= self.penalty
            return r, True, 'max_pas'
        return r, False, 'ok'
```
- `STOP` : récompense **0** si la configuration est admissible, sinon **−5** (la pénalité) ; l'épisode est terminé ;
- sinon : on récupère l'antenne désignée par l'action ; si c'est une réactivation, on la retire de `removed`, sinon on l'y ajoute (désactivation). On compte le pas, on note la configuration comme visitée et on recalcule la situation (`_refresh`) ;
- **récompense = SSL avant − SSL après** (moins le coût de pas, ici 0). Si le SSL baisse de 2 dB, on gagne +2. Si une réactivation le fait monter, la récompense est négative ;
- **nouveau : `if self.hpbw_pen and not rs.hpbw_ok(self.cur): r -= self.hpbw_pen`** : si, après ce pas, le HPBW est hors de `[0,9 ; 1,1]·H_ref`, on retire 1 à la récompense. Sur 71 antennes, la pénalité finale n'arrive qu'après une cinquantaine de pas : l'agent ne comprenait pas assez tôt qu'un retrait avait détérioré le faisceau. Sans ce terme, seules 8 directions sur 17 donnaient une solution admissible ; avec lui, 17 sur 17 ;
- si le nombre maximal de pas est atteint, l'épisode se termine, avec pénalité si la configuration n'est pas admissible ;
- sinon on renvoie `(récompense, False, 'ok')` et la partie continue.

Au total, le retour d'un épisode vaut « baisse totale du SSL − 1 × (pas hors intervalle HPBW) − pénalité éventuelle ». Ce n'est donc **plus exactement** la baisse du SSL : c'est un compromis pour guider l'apprentissage.

## 8. L'agent SARSA

### 8.1 `choose_action` : politique ε-gloutonne

```python
def choose_action(Q, o, valid, eps, rng, tie='random'):
    if eps > 0 and rng.random() < eps:
        return int(valid[rng.integers(len(valid))])
    q = np.array([Q[o, a] for a in valid])
    best = np.flatnonzero(q == q.max())
    return int(valid[best[rng.integers(len(best))]]) if tie == 'random' else int(valid[best[0]])
```
- avec la probabilité `eps`, l'agent **explore** : il choisit une action valide au hasard ;
- sinon, il **exploite** : il lit dans la table Q les notes `Q[o, a]` des actions valides et prend la meilleure. `best` regroupe les ex æquo (nombreux au début, quand tout vaut 0) ;
- `tie='random'` (entraînement) : on tire au hasard parmi les ex æquo ; `tie='first'` (test) : on prend toujours la première, pour que le résultat soit **reproductible**.

### 8.2 `run_episode` : un épisode et la règle SARSA

```python
def run_episode(env, Q, visits, alpha, gamma, eps, rng, learn=True, tie='random'):
    o = env.reset()
    a = choose_action(Q, o, env.valid_actions(), eps, rng, tie)
    ret, actions, end = 0.0, [], ''
    while True:
        actions.append(a)
        r, done, end = env.step(a)
        ret += r
        if done:
            target = r
        else:
            o2 = env.observation()
            a2 = choose_action(Q, o2, env.valid_actions(), eps, rng, tie)
            target = r + gamma * Q[o2, a2]
        if learn:
            Q[o, a] += alpha * (target - Q[o, a])                  # mise à jour SARSA
            visits[o, a] += 1
        if done:
            break
        o, a = o2, a2
    ok = env.best_removed is not None
    return dict(ret=ret, ssl_ref=env.rs.ref[1], ok=ok, ssl_best=env.best_ssl if ok else np.nan,
                removed_best=env.best_removed, actions=actions, end=end, final_ok=env.rs.admissible(env.cur))
```
- on remet le jeu à zéro, on lit l'observation `o` et on choisit la première action `a` ;
- boucle : on exécute l'action (`env.step`), on obtient la récompense `r` et on cumule le retour ;
- si l'épisode est fini, la **cible** est simplement `r` ;
- sinon on observe la nouvelle situation `o2` et on choisit **déjà** l'action suivante `a2` avec la même politique ; la cible est `r + γ·Q[o2, a2]` (`γ = 1` : la récompense future compte pleinement) ;
- **règle SARSA** : `Q[o,a] ← Q[o,a] + α·(cible − Q[o,a])`. On rapproche la note de la cible, d'un petit pas `α = 0,1`. Le nom SARSA vient de la suite (**S**tate, **A**ction, **R**eward, **S**tate, **A**ction) utilisée dans la formule. L'agent apprend avec l'action qu'il choisit **vraiment** (exploration comprise) : on dit qu'il est *on-policy* ;
- `visits` : compte combien de fois chaque couple (observation, action) a été mis à jour ;
- au test, `learn=False` : la boucle joue sans toucher à la table ;
- à la fin on renvoie un dictionnaire : le retour, le SSL du réseau plein, `ok` (a-t-on trouvé au moins une configuration admissible ?), le SSL de la **meilleure configuration admissible vue**, la liste de ses antennes éteintes (`removed_best`), la suite d'actions, la cause de fin.

## 9. Le réseau de départ et les outils d'évaluation

### 9.1 `max_per_ring` : le réseau complètement plein

```python
def max_per_ring(d_min=0.5):
    """Nombre MAXIMAL d'antennes par anneau : la distance (corde) entre deux antennes voisines doit rester >= d_min (en lambda).
    Avec d_min = 0,5 : [1, 8, 14, 21, 27] = 71 antennes. Ajouter une antenne dans un anneau violerait d_min."""
    out = []
    for m in range(N_RINGS):
        r = (R0 + DR * m) / LAMBDA
        out.append(1 if d_min >= 2 * r else int(np.floor(np.pi / np.arcsin(d_min / (2 * r)) + 1e-9)))
    return np.array(out)
```
- Pour chaque anneau `m`, on calcule son rayon `r` en longueurs d'onde (0,2 ; 0,7 ; 1,2 ; 1,7 ; 2,2) ;
- `N` antennes régulièrement espacées sur un cercle de rayon `r` sont séparées par une **corde** `2·r·sin(π/N)`. On veut que cette corde reste **≥ `d_min`** (0,5 λ par défaut). En résolvant, `N ≤ π / arcsin(d_min / (2r))` ; on prend la partie entière (`floor`) ;
- si `d_min ≥ 2r`, même deux antennes ne tiendraient pas : l'anneau n'en a qu'**une** (c'est le cas de l'anneau 1, de rayon 0,2 λ) ;
- résultat pour `d_min = 0,5` : **`[1, 8, 14, 21, 27]` = 71 antennes**. On ne peut plus en ajouter dans aucun anneau sans que deux voisines soient plus proches que 0,5 λ ;
- le `1e-9` évite une erreur d'arrondi quand le calcul tombe exactement sur un entier.

### 9.2 Réseaux aléatoires (utilisés pour les tests et l'ancien mode)

```python
def random_arch(rng, n_min, n_max, n_tot_min):
    while True:
        arch = rng.integers(n_min, n_max + 1, size=N_RINGS)
        if arch.sum() >= n_tot_min:
            return arch


def random_reseaux(rng, n, spec, n_min=1, n_max=10, n_tot_min=18, th_lo=5.0, th_hi=175.0):
    out = []
    while len(out) < n:
        rs = Reseau(random_arch(rng, n_min, n_max, n_tot_min), rng.uniform(th_lo, th_hi), spec)
        if rs.feasible_start():
            out.append(rs)
    return out
```
- `random_arch` : tire un nombre d'antennes entre `n_min` et `n_max` pour chacun des 5 anneaux, et recommence tant que le total est inférieur à 18 ;
- `random_reseaux` : fabrique `n` réseaux pleins avec une direction `θ0` tirée entre 5° et 175°, en ne gardant que ceux qui ont au moins 18 antennes (sinon le gain minimal serait impossible).
- Ces fonctions ne servent **plus à l'entraînement** (sauf avec `--random_arch`), mais à l'évaluation d'autres architectures (chapitre 10 du rapport).

### 9.3 Évaluation de la politique apprise

```python
def evaluate_greedy(reseaux, Q):
    rng = np.random.default_rng(0)
    return [run_episode(Env(rs), Q, None, 0.0, 1.0, 0.0, rng, learn=False, tie='first') for rs in reseaux]
```
`evaluate_greedy` : fait jouer la politique **gloutonne** (`eps = 0`, pas d'apprentissage) sur des réseaux donnés et renvoie les résultats. Elle sert à la **validation** pendant l'entraînement.

## 10. `main()` : l'entraînement

### 10.1 Options

```python
def main():
    clear_console()
    p = argparse.ArgumentParser()
    p.add_argument('--g_lo', type=float, default=25.0); p.add_argument('--g_hi', type=float, default=27.0)
    p.add_argument('--h_rel', type=float, default=0.10, help="demi-largeur relative de l'intervalle HPBW autour de H_ref")
    p.add_argument('--eps_theta', type=float, default=1.0)
    p.add_argument('--d_min', type=float, default=0.5, help="distance minimale entre deux antennes voisines (en lambda) : fixe le réseau PLEIN")
    p.add_argument('--random_arch', action='store_true', help="ancien mode : réseaux pleins de tailles aléatoires (au lieu du réseau complètement plein)")
    p.add_argument('--theta_step', type=float, default=5.0, help="pas (deg) des directions theta0 vues à l'entraînement")
    p.add_argument('--resume', action='store_true', help="reprendre l'entraînement depuis le dernier point de sauvegarde (checkpoint)")
    p.add_argument('--max_seconds', type=float, default=0, help="s'arrêter proprement après N secondes (puis relancer avec --resume) ; 0 = pas de limite")
    p.add_argument('--n_min', type=int, default=1); p.add_argument('--n_max', type=int, default=10)
    p.add_argument('--n_tot_min', type=int, default=18)
    p.add_argument('--episodes', type=int, default=6000)
    p.add_argument('--alpha', type=float, default=0.1); p.add_argument('--gamma', type=float, default=1.0)
    p.add_argument('--eps_start', type=float, default=1.0); p.add_argument('--eps_min', type=float, default=0.02)
    p.add_argument('--step_cost', type=float, default=0.0); p.add_argument('--hpbw_pen', type=float, default=0.0, help="pénalité par pas hors de l'intervalle HPBW"); p.add_argument('--penalty', type=float, default=5.0)
    p.add_argument('--seed', type=int, default=46); p.add_argument('--eval_every', type=int, default=500)
    p.add_argument('--n_val', type=int, default=30); p.add_argument('--tag', type=str, default='')
    args = p.parse_args()
```
- `argparse` définit les options. Les principales :
  - `--episodes` (6000 par défaut ; **3000 utilisés** pour les tables livrées), `--alpha` (0,1 : taille du pas d'apprentissage), `--gamma` (1), `--eps_start` (1) et `--eps_min` (0,02) pour l'exploration, `--penalty` (5), `--seed` (46 : rend les résultats reproductibles) ;
  - **`--d_min`** (0,5) : distance minimale entre deux antennes voisines, qui fixe le réseau complètement plein ;
  - **`--theta_step`** (5) : pas de la grille des directions `θ0` vues à l'entraînement ;
  - **`--hpbw_pen`** (0 par défaut, **1,0 pour l'entraînement final**) : pénalité par pas hors de l'intervalle HPBW ;
  - **`--random_arch`** : revenir à l'ancien mode (réseaux aléatoires) ; `--n_min`, `--n_max`, `--n_tot_min` ne servent que dans ce mode ;
  - **`--max_seconds`** et **`--resume`** : s'arrêter proprement après N secondes en sauvegardant un point de reprise, puis relancer la même commande avec `--resume` ;
  - `--n_val` (30 directions de validation), `--eval_every` (500), `--tag` (suffixe des fichiers de sortie).

### 10.2 Préparation

```python
    suffix = f'_{args.tag}' if args.tag else ''
    d = os.path.dirname(os.path.abspath(__file__))
    spec = dict(g_lo=args.g_lo, g_hi=args.g_hi, h_rel=args.h_rel, eps_theta=args.eps_theta)
    rng = np.random.default_rng(args.seed)
    eps_decay = (args.eps_min / args.eps_start) ** (1.0 / (0.6 * args.episodes))
    full = max_per_ring(args.d_min)
    thetas = np.arange(5.0, 175.0 + 1e-9, args.theta_step)
    pool = {}                                                       # un Reseau par direction theta0 (le cache de métriques est réutilisé)
    def get_reseau(th):
        k = round(float(th), 3)
        if k not in pool:
            pool[k] = Reseau(full, th, spec)
        return pool[k]
    if args.random_arch:
        val = random_reseaux(np.random.default_rng(args.seed + 1), args.n_val, spec, args.n_min, args.n_max, args.n_tot_min)
    else:
        val = [get_reseau(th) for th in np.random.default_rng(args.seed + 1).choice(thetas, size=args.n_val, replace=False)]
        print(f"Réseau de départ COMPLÈTEMENT PLEIN (distance min. {args.d_min} λ entre antennes voisines) : {[int(x) for x in full]} = {int(full.sum())} antennes")
    print(f"Cahier des charges : gain {spec['g_lo']}-{spec['g_hi']} dB, HPBW dans H_ref ± {100*spec['h_rel']:.0f} %, theta0 ± {spec['eps_theta']} deg")
```
- `suffix` : si on donne `--tag d2`, les fichiers s'appellent `q_table_d2.npy`, etc. (pour ne pas écraser les autres) ; `d` : le dossier du script ; `spec` : le cahier des charges ; `rng` : le générateur aléatoire (graine) ;
- `eps_decay` : le facteur par lequel `ε` est multiplié à chaque épisode, choisi pour que `ε` aille de 1 à 0,02 en **60 % des épisodes** ;
- `full = max_per_ring(args.d_min)` : le réseau complètement plein `[1, 8, 14, 21, 27]` ;
- `thetas` : la grille de directions 5°, 10°, …, 175° (35 valeurs avec `--theta_step 5`) ;
- `pool` et `get_reseau(th)` : **un seul objet `Reseau` par direction**, créé la première fois puis réutilisé. Chaque `Reseau` garde un cache des diagrammes déjà calculés : les épisodes suivants sur la même direction rejouent des configurations connues, ce qui accélère beaucoup l'entraînement ;
- `val` : 30 directions de **validation**, tirées dans la grille avec la graine `seed + 1`, évaluées sans apprentissage (en mode `--random_arch`, 30 réseaux aléatoires) ;
- on affiche le réseau de départ, avec son nombre d'antennes, et le cahier des charges.

### 10.3 Initialisation et reprise

```python
    Q = np.zeros((N_OBS, N_ACTIONS)); visits = np.zeros((N_OBS, N_ACTIONS), dtype=np.int64)
    H = dict(ret=np.zeros(args.episodes), red=np.full(args.episodes, np.nan), ok=np.zeros(args.episodes), eps=np.zeros(args.episodes))
    val_eps, val_red, val_ok = [], [], []
    t0 = time.time()
    ck = os.path.join(d, f'checkpoint{suffix}.pkl')
    start = 0
    if args.resume and os.path.exists(ck):
        import pickle
        with open(ck, 'rb') as f:
            st = pickle.load(f)
        Q, visits, H = st['Q'], st['visits'], st['H']
        val_eps, val_red, val_ok, start = st['val_eps'], st['val_red'], st['val_ok'], st['ep']
        rng.bit_generator.state = st['rng']
        print(f"Reprise de l'entraînement à l'épisode {start}.")
```
- `Q` : la table Q (360 lignes × 6 colonnes) au départ **toute à 0** : l'agent ne sait rien ; `visits` : compteur de mises à jour ;
- `H` : l'historique de chaque épisode (retour, baisse de SSL, admissibilité, `ε`) ; `val_eps`, `val_red`, `val_ok` : les mesures de validation ; `t0` : le chronomètre ;
- `ck` : le fichier de point de reprise `checkpoint<suffix>.pkl` ;
- avec `--resume`, si ce fichier existe, on recharge `Q`, les visites, l'historique, les mesures de validation, le numéro d'épisode et **l'état du générateur aléatoire** : l'entraînement reprend exactement où il s'était arrêté.

### 10.4 La boucle d'entraînement

```python
    for ep in range(start, args.episodes):
        eps = max(args.eps_min, args.eps_start * eps_decay ** ep)
        if args.random_arch:
            rs = Reseau(random_arch(rng, args.n_min, args.n_max, args.n_tot_min), rng.uniform(5, 175), spec)
        else:
            rs = get_reseau(rng.choice(thetas))
        if not rs.feasible_start():
            continue
        res = run_episode(Env(rs, args.step_cost, args.penalty, hpbw_pen=args.hpbw_pen), Q, visits, args.alpha, args.gamma, eps, rng)
        H['ret'][ep], H['ok'][ep], H['eps'][ep] = res['ret'], float(res['ok']), eps
        if res['ok']:
            H['red'][ep] = res['ssl_ref'] - res['ssl_best']
        if (ep + 1) % args.eval_every == 0:
            v = evaluate_greedy(val, Q)
            okv = [x for x in v if x['ok']]
            val_eps.append(ep + 1); val_ok.append(len(okv) / len(v))
            val_red.append(np.mean([x['ssl_ref'] - x['ssl_best'] for x in okv]) if okv else np.nan)
            w = slice(max(0, ep - 499), ep + 1)
            print(f"ep {ep+1:6d} | eps {eps:.3f} | entraînement : admissible {100*H['ok'][w].mean():5.1f} % | validation gloutonne : "
                  f"admissible {100*val_ok[-1]:5.1f} %, baisse SSL {val_red[-1]:.2f} dB | {time.time()-t0:5.0f} s", flush=True)
            if args.max_seconds and time.time() - t0 > args.max_seconds and ep + 1 < args.episodes:
                import pickle
                with open(ck, 'wb') as f:
                    pickle.dump(dict(Q=Q, visits=visits, H=H, val_eps=val_eps, val_red=val_red, val_ok=val_ok, ep=ep + 1,
                                     rng=rng.bit_generator.state), f)
                raise SystemExit(f"Pause à l'épisode {ep + 1}. Relance la même commande avec --resume pour continuer.")
```
- `eps` : l'exploration de cet épisode (de 1 vers 0,02) ;
- on prend le **réseau plein de la direction tirée** (`get_reseau(rng.choice(thetas))`) : c'est ici qu'on voit qu'il n'y a pas de jeu de données (en mode `--random_arch`, on fabrique un réseau aléatoire) ;
- `run_episode(...)` joue l'épisode **avec apprentissage** : la table Q est modifiée ; on lui passe `hpbw_pen` pour la pénalité de faisceau ;
- on enregistre le retour, si une solution admissible a été trouvée, et la baisse de SSL obtenue ;
- tous les 500 épisodes : on mesure la politique gloutonne sur les 30 directions de validation, on calcule la part admissible et la baisse moyenne du SSL, puis on affiche une ligne de progression (épisode, `ε`, % admissible à l'entraînement et en validation, baisse de SSL, temps) ;
- **point de reprise** : si `--max_seconds` est dépassé (et qu'il reste des épisodes), on écrit le checkpoint et on quitte avec le message « Pause… Relance la même commande avec --resume ». Cela permet de découper un entraînement long en plusieurs lancements.

### 10.5 Sauvegarde

```python
    if os.path.exists(ck):
        os.remove(ck)
    np.save(os.path.join(d, f'q_table{suffix}.npy'), Q)
    scipy.io.savemat(os.path.join(d, f'q_table{suffix}.mat'), {'q_table': Q})
    np.save(os.path.join(d, f'visites_Q{suffix}.npy'), visits)
    np.save(os.path.join(d, f'historique_training{suffix}.npy'),
            dict(retour=H['ret'], baisse_ssl=H['red'], admissible=H['ok'], epsilon=H['eps'], val_episodes=np.array(val_eps),
                 val_baisse_ssl=np.array(val_red), val_admissible=np.array(val_ok)), allow_pickle=True)
    np.savez(os.path.join(d, f'sarsa_config{suffix}.npz'), g_lo=spec['g_lo'], g_hi=spec['g_hi'], h_rel=spec['h_rel'],
             eps_theta=spec['eps_theta'], alpha=args.alpha, gamma=args.gamma, episodes=args.episodes, seed=args.seed,
             step_cost=args.step_cost, penalty=args.penalty, n_min=args.n_min, n_max=args.n_max, n_tot_min=args.n_tot_min,
             d_min=args.d_min, full_arch=full, hpbw_pen=args.hpbw_pen)
```
- si l'entraînement est terminé, on supprime le checkpoint devenu inutile ;
- `q_table.npy` : **la table apprise**, que `test.py` relira ; `q_table.mat` : la même pour MATLAB ;
- `visites_Q.npy` : combien de fois chaque case a été mise à jour (permet de voir les situations jamais rencontrées) ;
- `historique_training.npy` : les courbes d'apprentissage ;
- `sarsa_config.npz` : le cahier des charges et les hyperparamètres utilisés, **avec `d_min`, `full_arch` (le réseau de départ) et `hpbw_pen`**. **`test.py` le relit** pour appliquer exactement les mêmes contraintes, et pour reconstruire le réseau plein quand on ne donne pas `--arch`.

### 10.6 Figures et fin

```python
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    mm = lambda x, w=300: np.convolve(np.nan_to_num(x, nan=0.0), np.ones(w) / w, mode='valid')
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(mm(H['ok']) * 100); ax[0].set_title("Épisodes admissibles (%, moyenne glissante)"); ax[0].set_xlabel("épisode")
    ax[1].plot(val_eps, val_red, 'o-'); ax[1].set_title("Validation : baisse moyenne du SSL (dB)"); ax[1].set_xlabel("épisode")
    ax[2].plot(val_eps, 100 * np.array(val_ok), 'o-'); ax[2].set_title("Validation : % de réseaux avec solution admissible"); ax[2].set_xlabel("épisode")
    for a_ in ax: a_.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(os.path.join(d, f'courbes_SARSA{suffix}.png'), dpi=150)
    print(f"\n✅ q_table{suffix}, visites_Q{suffix}, historique_training{suffix}, sarsa_config{suffix}, courbes_SARSA{suffix}.png enregistrés.")
```
- `matplotlib.use('Agg')` : dessiner sans ouvrir de fenêtre ; `mm` : une moyenne glissante sur 300 épisodes, pour lisser les courbes ;
- on trace `courbes_SARSA.png` : (1) le pourcentage d'épisodes admissibles pendant l'entraînement ; (2) la baisse moyenne du SSL en validation ; (3) le pourcentage de directions de validation avec une solution admissible ;
- message de confirmation.

```python
if __name__ == '__main__':
    main()
```
Le garde-fou habituel : `main()` ne s'exécute que si on lance `python training.py`, et **pas** quand `test.py` fait `import training as T` (il réutilise alors seulement les fonctions).

---

## Résumé du flux

```
pour chaque épisode (3 000 fois) :
    direction θ0 tirée dans la grille  ->  réseau plein de 71 antennes  ->  Env.reset()  ->  observation o (0..359)
    répéter (≈ 50 pas) :
        action a (ε-gloutonne)  ->  Env.step(a) :
              désigne une antenne par le critère de a, la change, recalcule le diagramme
              récompense r = baisse du SSL  -  1 si HPBW hors intervalle
        action suivante a2  ->  Q[o,a] += α (r + Q[o2,a2] - Q[o,a])
    jusqu'à STOP (permis seulement si ≤ 22 antennes actives) ou nombre maximal de pas (59)
tous les 500 épisodes : validation gloutonne sur 30 directions
à la fin : q_table.npy + sarsa_config.npz + historique + courbes_SARSA.png
```

## Commande utilisée pour les tables livrées

```
python training.py --episodes 3000 --seed 46 --tag d2 --hpbw_pen 1.0 --theta_step 5.0
```
(≈ 15 minutes ; `q_table.npy` livrée = copie de `q_table_d2.npy`.) Pour découper : ajouter `--max_seconds 500`, puis relancer avec `--resume`.

## Comment lire les résultats

- **« admissible » en entraînement** : part des épisodes où une configuration respectant gain, HPBW et direction a été trouvée. Elle passe d'environ 84 % (début, exploration) à environ 99 % (fin).
- **Baisse du SSL** : `SSL_ref − SSL_final`. Un SSL est un nombre **négatif** en dB : `−6 dB → −10 dB` est une **amélioration** de 4 dB (le lobe secondaire est plus bas). Ici le réseau plein vaut −15,66 dB ; la baisse moyenne mesurée est de 3 à 3,5 dB, très variable selon `θ0` (de −1,7 à +5,5 dB).
- **Validation** : mesure faite avec `ε = 0` sur des directions fixes ; c'est elle qui montre si l'agent progresse (≈ 2,1 à 2,8 dB au début, ≈ 3,2 à 3,4 dB à la fin).
- **Résultat honnête** : l'apprentissage est utile sur ce réseau (la table vide ne trouve une solution admissible que pour 8 directions sur 60, la table apprise pour 59 à 60), et la baisse du SSL dépasse d'environ 1 dB celle du glouton « HPBW sûr ». Mais le recuit simulé fait mieux (environ 1,2 dB), et sur d'autres architectures la table n'est pas meilleure qu'une table vide (voir le rapport, chapitre 10).
