"""
GAIA - Partie 1 : generateur de heightmap par bruit fractal (fBm).

Principe
--------
Le fBm (fractional Brownian motion) additionne plusieurs "octaves" d'un bruit
de gradient (ici le bruit de Perlin) :

    h(x, y) = somme pour i = 0..octaves-1 de  gain^i * perlin(lacunarite^i * (x, y) / echelle)

- chaque octave a une frequence multipliee par la LACUNARITE (souvent 2) ;
- et une amplitude multipliee par le GAIN (souvent 0.5).
Les premieres octaves donnent les grandes collines, les suivantes les details.

Sortie
------
- <nom>.png      : PNG 16 bits en niveaux de gris, taille valide pour un Landscape
                   Unreal (1009, 2017...). On utilise toute la plage 0..65535
                   pour avoir la meilleure precision.
- <nom>.json     : tous les parametres + l'echelle Z a saisir dans Unreal.
- <nom>_apercu.png : apercu 8 bits (pour le rapport et les slides).

Reproductibilite
----------------
Meme seed + memes parametres => fichier identique, octet pour octet.
Tout l'aleatoire vient d'un seul generateur numpy.random.default_rng(seed).

Exemples
--------
    python fbm_heightmap.py --preset collines
    python fbm_heightmap.py --seed 123 --octaves 7 --gain 0.55 --lacunarite 2.0 \
                            --echelle 450 --hauteur 150 --taille 1009 --nom test

Dependance : numpy uniquement (le PNG est ecrit a la main avec zlib).
"""

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np

# Tailles de Landscape Unreal
TAILLES_UNREAL = (127, 253, 505, 1009, 2017, 4033, 8129)

# Les 3 configurations de monde demandees par le sujet.
PRESETS = {
    # Foret de collines : relief doux, le monde "principal" de GAIA.
    "collines": dict(seed=42, octaves=6, gain=0.50, lacunarite=2.0,
                     echelle=400.0, hauteur=120.0, exposant=1.0),
    # Relief marque : plus d'octaves et un gain plus fort => plus rugueux.
    "montagnes": dict(seed=7, octaves=8, gain=0.58, lacunarite=2.1,
                      echelle=600.0, hauteur=300.0, exposant=1.6),
    # Plaine humide : peu d'octaves, gain faible, faible hauteur.
    "plaine": dict(seed=2026, octaves=4, gain=0.40, lacunarite=2.0,
                   echelle=250.0, hauteur=40.0, exposant=0.8),
}


# ---------------------------------------------------------------------------
# Bruit de Perlin 2D (version vectorisee NumPy)
# ---------------------------------------------------------------------------
def _fondu(t):
    """Courbe de lissage de Perlin (2002) : 6t^5 - 15t^4 + 10t^3."""
    return t * t * t * (t * (t * 6 - 15) + 10)


def perlin2d(x, y, perm, gradients):
    """Bruit de Perlin aux points (x, y). Resultat environ dans [-0.7, 0.7]."""
    xi = np.floor(x).astype(np.int64)
    yi = np.floor(y).astype(np.int64)
    xf = x - xi
    yf = y - yi
    xi &= 255
    yi &= 255

    def grad(ix, iy, dx, dy):
        # Le tableau de permutation donne un gradient pseudo-aleatoire par coin.
        g = gradients[perm[perm[ix] + iy] & 7]
        return g[..., 0] * dx + g[..., 1] * dy

    n00 = grad(xi, yi, xf, yf)
    n10 = grad(xi + 1, yi, xf - 1, yf)
    n01 = grad(xi, yi + 1, xf, yf - 1)
    n11 = grad(xi + 1, yi + 1, xf - 1, yf - 1)

    u = _fondu(xf)
    v = _fondu(yf)
    nx0 = n00 + u * (n10 - n00)
    nx1 = n01 + u * (n11 - n01)
    return nx0 + v * (nx1 - nx0)


# ---------------------------------------------------------------------------
# fBm
# ---------------------------------------------------------------------------
def fbm(taille, seed, octaves, gain, lacunarite, echelle, exposant=1.0):
    """Renvoie une carte de hauteur dans [0, 1], de forme (taille, taille)."""

    # ---- 1. Le générateur aléatoire ----
    # UN SEUL générateur, initialisé par la seed.
    rng = np.random.default_rng(seed)

    # ---- 2. La table de permutation ----
    # On mélange les nombres 0..255. Cette table sert à attribuer à chaque coin de la grille de Perlin une direction "au hasard"
    # mais toujours la même pour un coin donné.
    # On la recopie deux fois (512 cases) : dans perlin2d on calcule perm[perm[x] + y], et perm[x] + y peut dépasser 255.
    p = rng.permutation(256)
    perm = np.concatenate([p, p])

    # ---- 3. Les 8 directions de gradient ----
    # 8 vecteurs de longueur 1, tous les 45° : (1,0), (0,7;0,7), (0,1)...
    # Chaque coin de la grille recevra une de ces 8 directions.
    angles = np.arange(8) * (np.pi / 4)
    gradients = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    # ---- 4. Les coordonnées de tous les pixels ----
    # ys[i, j] = i et xs[i, j] = j : deux tableaux 1009 x 1009. numpy pour gagner en perf
    ys, xs = np.mgrid[0:taille, 0:taille].astype(np.float64)

    # La carte de hauteur, vide au départ (que des 0).
    h = np.zeros((taille, taille), dtype=np.float64)

    # ---- 5. La boucle des octaves ----
    amplitude = 1.0              # poids de la 1re couche
    frequence = 1.0 / echelle    # 1re couche : une "colline" fait environ `echelle` pixels

    for _ in range(octaves):
        # Décalage aléatoire de chaque couche.
        # Le bruit de Perlin vaut 0 sur les points entiers de sa grille.
        # Sans décalage, toutes les couches vaudraient 0 aux mêmes endroits
        # (à l'origine notamment) et on verrait un motif régulier.
        ox, oy = rng.uniform(0, 256, size=2)

        # On calcule une couche de Perlin à cette fréquence,
        # on la multiplie par son poids, et on l'ajoute à la carte.
        h += amplitude * perlin2d(xs * frequence + ox,
                                  ys * frequence + oy,
                                  perm, gradients)

        # Couche suivante :
        amplitude *= gain          # plus faible  (gain 0,5 -> moitié moins haute)
        frequence *= lacunarite    # plus fine    (lacunarité 2 -> formes 2x plus petites)

    # ---- 6. Normalisation dans [0, 1] ----
    # La somme des couches donne des valeurs quelconques (par ex. -0,9..+1,1).
    # On les ramène entre 0 (point le plus bas) et 1 (point le plus haut),
    # pour utiliser toute la plage du PNG 16 bits.
    h = (h - h.min()) / (h.max() - h.min())

    # ---- 7. Redistribution des hauteurs ----
    # h est entre 0 et 1, donc h ** exposant reste entre 0 et 1, mais :
    #   exposant > 1 : les valeurs basses baissent  -> vallées plates, sommets pointus
    #                  (0,5 ** 2 = 0,25)
    #   exposant < 1 : les valeurs basses montent   -> plateaux
    #                  (0,5 ** 0,5 = 0,71)
    if exposant != 1.0:
        h = h ** exposant

    return h

# ---------------------------------------------------------------------------
# Ecriture PNG
# ---------------------------------------------------------------------------
def ecrire_png_gris(chemin, image, bits):
    """Ecrit une image en niveaux de gris (8 ou 16 bits) au format PNG."""
    hauteur, largeur = image.shape
    if bits == 16:
        donnees = image.astype(">u2")  # le PNG stocke en big-endian
    else:
        donnees = image.astype(np.uint8)
    # Chaque ligne commence par un octet de filtre (0 = aucun filtre).
    brut = b"".join(b"\x00" + ligne.tobytes() for ligne in donnees)

    def bloc(type_, contenu):
        return (struct.pack(">I", len(contenu)) + type_ + contenu
                + struct.pack(">I", zlib.crc32(type_ + contenu) & 0xFFFFFFFF))

    # IHDR : largeur, hauteur, profondeur, type de couleur 0 (gris)...
    ihdr = struct.pack(">IIBBBBB", largeur, hauteur, bits, 0, 0, 0, 0)
    with open(chemin, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(bloc(b"IHDR", ihdr))
        f.write(bloc(b"IDAT", zlib.compress(brut, 9)))
        f.write(bloc(b"IEND", b""))


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--octaves", type=int)
    parser.add_argument("--gain", type=float)
    parser.add_argument("--lacunarite", type=float)
    parser.add_argument("--echelle", type=float)
    parser.add_argument("--hauteur", type=float)
    parser.add_argument("--exposant", type=float)
    parser.add_argument("--taille", type=int, default=1009, choices=TAILLES_UNREAL)
    parser.add_argument("--nom")
    parser.add_argument("--dossier", default="heightmaps")
    args = parser.parse_args()

    # Valeurs : d'abord le preset (ou "collines" par defaut), puis les arguments.
    params = dict(PRESETS[args.preset or "collines"])
    for cle in params:
        valeur = getattr(args, cle)
        if valeur is not None:
            params[cle] = valeur

    #On check si les valeurs donnés sont utilisable
    if not 0 < params["gain"] < 1:
        parser.error("le gain doit etre entre 0 et 1")
    if params["octaves"] < 1 or params["echelle"] <= 0 or params["hauteur"] <= 0:
        parser.error("octaves >= 1, echelle > 0 et hauteur > 0")

    nom = args.nom or f"{args.preset or 'monde'}_s{params['seed']}_{args.taille}"
    dossier = Path(args.dossier)
    dossier.mkdir(parents=True, exist_ok=True)

    #On appel fbm pour calculer la hauteur.
    # La hauteur ne change pas l'image : elle donne l'echelle Z dans Unreal.
    h = fbm(args.taille, **{k: v for k, v in params.items() if k != "hauteur"})

    #On Converti en 16bits
    h16 = np.round(h * 65535).astype(np.uint16)
    #On écrit les fihciers png et apercu png
    ecrire_png_gris(dossier / f"{nom}.png", h16, 16)
    ecrire_png_gris(dossier / f"{nom}_apercu.png", np.round(h * 255), 8)

    # ---- 1. Calcul de l'échelle Z à saisir dans Unreal ----
    # Unreal lit le PNG 16 bits : valeurs de 0 à 65 535.
    # Avec une échelle Z de 100, toute cette plage couvre 512 m
    # (de -256 m à +256 m, la valeur 32 768 étant la hauteur 0).
    # Pour obtenir notre dénivelé, on fait une règle de trois :
    #   512 m  <->  Z = 100
    #   hauteur <->  Z = hauteur * 100 / 512
    # Exemple : collines, 120 m  ->  Z = 120 * 100 / 512 = 23,4375
    echelle_z = params["hauteur"] * 100.0 / 512.0

    # ---- 2. On rassemble toutes les infos du monde dans un dictionnaire ----
    infos = dict(
        params,  # copie tous les paramètres : seed, octaves, gain,
        # lacunarité, échelle, hauteur, exposant
        taille=args.taille,  # nombre de sommets par côté (1009)
        fichier=f"{nom}.png",  # nom du PNG associé
        unreal=dict(  # sous-partie : réglages d'import Unreal
            echelle_x=100.0,  # 100 = 1 m entre deux sommets (Unreal compte en cm)
            echelle_y=100.0,
            echelle_z=round(echelle_z, 4),  # calculée plus haut, arrondie à 4 décimales
            cote_m=(args.taille - 1) * 1.0,  # taille du terrain en mètres :
            # 1009 sommets = 1008 intervalles de 1 m
        ),
    )

    # ---- 3. On écrit ce dictionnaire dans un fichier .json à côté du PNG ----
    # "w" : on écrit (en écrasant l'ancien fichier s'il existe).
    # encoding="utf-8" : pour que les accents passent bien sous Windows.
    with open(dossier / f"{nom}.json", "w", encoding="utf-8") as f:
        # indent=2 : fichier lisible, avec retours à la ligne et indentation.
        # ensure_ascii=False : écrit "é" tel quel au lieu de "\u00e9".
        json.dump(infos, f, indent=2, ensure_ascii=False)

    # ---- 4. Message dans le terminal pour l'utilisateur ----
    print(f"OK : {dossier / (nom + '.png')}")
    print(f"Import Unreal : Scale X=100  Y=100  Z={echelle_z:.4f}  "
          f"(terrain de {args.taille - 1} m de cote, {params['hauteur']} m de denivele)")


# ---- 5. Point d'entrée du programme ----
if __name__ == "__main__":
    main()
