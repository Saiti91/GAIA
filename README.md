# GAIA – écosystème virtuel procédural (ESGI 4A RVJV)

Binôme : Stéphane (partie 1 Monde, partie 2 Végétal) · Tanguy (partie 3 Faune).
Moteur : Unreal Engine (même version pour les deux !).

## Organisation

```
GAIA/                      racine du dépôt = dossier du projet Unreal
├─ GAIA.uproject
├─ Config/                 versionné
├─ Content/GAIA/
│  ├─ Maps/                L_Main (carte commune), L_Test_Stephane, L_Test_Tanguy
│  ├─ Monde/               Landscape, matériaux de terrain       (Stéphane)
│  ├─ Vegetal/             L-system, Lenia / mycélium            (Stéphane)
│  └─ Faune/               cerfs, renards, perceptron, AG        (Tanguy)
├─ Data/Heightmaps/        heightmaps retenues (.png + .json)
└─ Tools/heightmap/        fbm_heightmap.py
```

Règle : chacun ne modifie que ses dossiers et sa carte de test.
La carte commune `L_Main` n'est modifiée que par une personne à la fois (prévenir l'autre).

## Partie 1 – Générer un terrain

```
cd Tools/heightmap
python fbm_heightmap.py --preset collines
python fbm_heightmap.py --preset montagnes
python fbm_heightmap.py --preset plaine
```

| Paramètre | Rôle |
|---|---|
| `--seed` | graine : même seed + mêmes paramètres = même fichier |
| `--octaves` | nombre de couches de bruit (plus = plus de détails) |
| `--gain` | amplitude gardée d'une octave à l'autre, 0..1 (rugosité) |
| `--lacunarite` | multiplication de la fréquence d'une octave à l'autre (≈ 2) |
| `--echelle` | taille en pixels des plus grandes collines |
| `--hauteur` | dénivelé total en mètres (donne l'échelle Z Unreal) |
| `--exposant` | redistribution des hauteurs (1 = aucune) |
| `--taille` | 1009, 2017… (tailles de Landscape valides) |

Le `.json` produit à côté du `.png` contient tous les paramètres et l'échelle Z à saisir dans Unreal.

| Monde | seed | octaves | gain | lacunarité | échelle | hauteur | exposant | Z Unreal |
|---|---|---|---|---|---|---|---|---|
| collines | 42 | 6 | 0,50 | 2,0 | 400 | 120 m | 1,0 | 23,4375 |
| montagnes | 7 | 8 | 0,58 | 2,1 | 600 | 300 m | 1,6 | 58,5938 |
| plaine | 2026 | 4 | 0,40 | 2,0 | 250 | 40 m | 0,8 | 7,8125 |

Dépendance : `pip install numpy`.

## Partie 2 – Arbres par L-system

```
cd Tools/lsystem
python lsystem_arbres.py                 # SM_Chene, SM_Conifere, SM_Buisson (.glb) dans arbres/
python lsystem_arbres.py --espece buisson --iterations 2 --chaine   # affiche la chaîne dérivée
python placement_arbres.py ../../Data/Heightmaps/collines_s42_1009.png
```

- **L-system paramétrique** : modules à paramètres `A(l, w)` (longueur, rayon), règles = fonctions des paramètres, angles légèrement aléatoires tirés de la seed.
- **Tortue 3D** : repère H/L/U ; `F` avance, `+ -` lacet, `& ^` tangage, `/ \` roulis, `[ ]` pile. L'angle vient du paramètre du module.
- **Diamètre** : modèle du tuyau, r_parent^2,5 = Σ r_enfant^2,5.
- **Tropisme** : les branches du conifère sont tirées vers le bas (gravité).

| Espèce | Seed | Itérations | Hauteur | Règle principale |
|---|---|---|---|---|
| Chêne | 1 | 6 | ≈ 15 m | A → F [&A] [&A] [&A] (3 enfants, roulis 137,5°) |
| Conifère | 2 | 12 | ≈ 15 m | T → F [&B]×5 T (verticilles, croissance par le haut) |
| Buisson | 3 | 5 | ≈ 2 m | S → [&A]×5 ; A → F [+A] [−A] |

**Placement** (`placement_arbres.py`) : la heightmap de la partie 1 décide où poussent les plantes. Pas d'arbre si pente > 0,25 (roche) ni au-dessus de la limite des arbres ; chêne en bas, conifère au-dessus de 45–75 m, buisson surtout sur les pentes ; clairières par un 2e fBm. Sortie : `<heightmap>_arbres.csv` (DataTable Unreal, coordonnées en cm relatives au Landscape) + aperçu PNG.

Ces deux scripts n'utilisent que `numpy`.
