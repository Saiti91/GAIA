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

# Tailles de Landscape recommandees par Unreal (nombre de sommets par cote).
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
    """Renvoie une carte de hauteur normalisee dans [0, 1], de forme (taille, taille)."""
    rng = np.random.default_rng(seed)

    # Table de permutation (doublee pour eviter les depassements d'indice).
    p = rng.permutation(256)
    perm = np.concatenate([p, p])

    # 8 directions de gradient regulierement reparties sur le cercle.
    angles = np.arange(8) * (np.pi / 4)
    gradients = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    ys, xs = np.mgrid[0:taille, 0:taille].astype(np.float64)
    h = np.zeros((taille, taille), dtype=np.float64)

    amplitude = 1.0
    frequence = 1.0 / echelle  # echelle = taille (en pixels) de la 1re octave
    for _ in range(octaves):
        # Decalage aleatoire par octave : le bruit de Perlin vaut 0 aux points
        # entiers ; sans decalage, toutes les octaves s'annulent a l'origine.
        ox, oy = rng.uniform(0, 256, size=2)
        h += amplitude * perlin2d(xs * frequence + ox, ys * frequence + oy,
                                  perm, gradients)
        amplitude *= gain
        frequence *= lacunarite

    # Normalisation dans [0, 1].
    h = (h - h.min()) / (h.max() - h.min())

    # Redistribution : exposant > 1 aplatit les vallees et pointe les sommets,
    # exposant < 1 donne des plateaux.
    if exposant != 1.0:
        h = h ** exposant
    return h


# ---------------------------------------------------------------------------
# Ecriture PNG (sans Pillow)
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
    parser = argparse.ArgumentParser(
        description="GAIA - heightmap fBm (PNG 16 bits pour Landscape Unreal)")
    parser.add_argument("--preset", choices=sorted(PRESETS),
                        help="configuration de monde predefinie")
    parser.add_argument("--seed", type=int, help="graine (reproductibilite)")
    parser.add_argument("--octaves", type=int, help="nombre de couches de bruit (detail)")
    parser.add_argument("--gain", type=float,
                        help="facteur d'amplitude entre octaves, 0..1 (rugosite)")
    parser.add_argument("--lacunarite", type=float,
                        help="facteur de frequence entre octaves (souvent 2)")
    parser.add_argument("--echelle", type=float,
                        help="taille en pixels des plus grandes collines")
    parser.add_argument("--hauteur", type=float,
                        help="denivele total en metres (sert a calculer l'echelle Z)")
    parser.add_argument("--exposant", type=float,
                        help="redistribution des hauteurs (1 = aucune)")
    parser.add_argument("--taille", type=int, default=1009, choices=TAILLES_UNREAL,
                        help="sommets par cote (taille de Landscape valide)")
    parser.add_argument("--nom", help="nom des fichiers de sortie")
    parser.add_argument("--dossier", default="heightmaps", help="dossier de sortie")
    args = parser.parse_args()

    # Valeurs : d'abord le preset (ou "collines" par defaut), puis les arguments.
    params = dict(PRESETS[args.preset or "collines"])
    for cle in params:
        valeur = getattr(args, cle)
        if valeur is not None:
            params[cle] = valeur

    if not 0 < params["gain"] < 1:
        parser.error("le gain doit etre entre 0 et 1")
    if params["octaves"] < 1 or params["echelle"] <= 0 or params["hauteur"] <= 0:
        parser.error("octaves >= 1, echelle > 0 et hauteur > 0")

    nom = args.nom or f"{args.preset or 'monde'}_s{params['seed']}_{args.taille}"
    dossier = Path(args.dossier)
    dossier.mkdir(parents=True, exist_ok=True)

    # La hauteur ne change pas l'image : elle donne l'echelle Z dans Unreal.
    h = fbm(args.taille, **{k: v for k, v in params.items() if k != "hauteur"})

    h16 = np.round(h * 65535).astype(np.uint16)
    ecrire_png_gris(dossier / f"{nom}.png", h16, 16)
    ecrire_png_gris(dossier / f"{nom}_apercu.png", np.round(h * 255), 8)

    # Dans Unreal, toute la plage 0..65535 correspond a 512 m quand Z = 100.
    # Donc Z = hauteur_m * 100 / 512 pour obtenir le denivele voulu.
    echelle_z = params["hauteur"] * 100.0 / 512.0
    infos = dict(params, taille=args.taille, fichier=f"{nom}.png",
                 unreal=dict(echelle_x=100.0, echelle_y=100.0,
                             echelle_z=round(echelle_z, 4),
                             cote_m=(args.taille - 1) * 1.0))
    with open(dossier / f"{nom}.json", "w", encoding="utf-8") as f:
        json.dump(infos, f, indent=2, ensure_ascii=False)

    print(f"OK : {dossier / (nom + '.png')}")
    print(f"Import Unreal : Scale X=100  Y=100  Z={echelle_z:.4f}  "
          f"(terrain de {args.taille - 1} m de cote, {params['hauteur']} m de denivele)")


if __name__ == "__main__":
    main()
