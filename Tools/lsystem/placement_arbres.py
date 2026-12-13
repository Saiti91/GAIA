"""
GAIA - Partie 2 : repartition des arbres selon la carte de la partie 1.

Entree  : la heightmap 16 bits et son .json (produits par fbm_heightmap.py).
Sortie  : un CSV pour une DataTable Unreal (une ligne = un arbre),
          plus un apercu PNG vu de dessus.

Regles (la carte module la repartition des plantes) :
- on calcule pour chaque point l'ALTITUDE (m) et la PENTE = 1 - Nz,
  exactement comme dans le materiau du terrain ;
- pas d'arbre sur la roche (pente > pente_max) ni dans la zone sommet
  (altitude > limite_arbres) ;
- chene en bas, conifere au-dessus de ~45-75 m (altitude reelle), buisson surtout sur les pentes et lisieres ;
- un second bruit fBm (seed differente) cree des clairieres ;
- les candidats sont sur une grille jitteree (espacement + decalage aleatoire).

Coordonnees : relatives au coin du Landscape, en cm.
Z = 0 au niveau de l'acteur Landscape (milieu du denivele), donc le
Blueprint doit etre place exactement a la Location du Landscape.

Exemple :
    python placement_arbres.py ../../Data/Heightmaps/collines_s42_1009.png
"""

import argparse
import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "heightmap"))
from fbm_heightmap import fbm  # noqa: E402

NOMS = ["Chene", "Conifere", "Buisson"]  # Espece = 0, 1, 2 dans le CSV


def lire_png16(chemin):
    """Lit un PNG gris 16 bits non filtre (ceux de fbm_heightmap.py)."""
    data = Path(chemin).read_bytes()
    pos, idat, largeur, hauteur = 8, b"", 0, 0
    while pos < len(data):
        n = int.from_bytes(data[pos:pos + 4], "big")
        type_ = data[pos + 4:pos + 8]
        contenu = data[pos + 8:pos + 8 + n]
        if type_ == b"IHDR":
            largeur, hauteur = int.from_bytes(contenu[:4], "big"), int.from_bytes(contenu[4:8], "big")
            if contenu[8] != 16 or contenu[9] != 0:
                raise SystemExit("Il faut un PNG gris 16 bits.")
        elif type_ == b"IDAT":
            idat += contenu
        pos += 12 + n
    brut = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(hauteur, 1 + 2 * largeur)
    if brut[:, 0].any():
        raise SystemExit("PNG filtre : regenere-le avec fbm_heightmap.py.")
    return brut[:, 1:].copy().view(">u2").astype(np.float64) / 65535.0


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def main():
    p = argparse.ArgumentParser(description="GAIA - placement des arbres")
    p.add_argument("heightmap", help="PNG 16 bits (un .json du meme nom doit exister)")
    p.add_argument("--seed", type=int, default=100, help="graine du placement")
    p.add_argument("--espacement", type=float, default=14.0, help="distance entre candidats (m)")
    p.add_argument("--densite", type=float, default=0.75, help="probabilite max de planter")
    p.add_argument("--pente-max", type=float, default=0.25, help="au-dessus : roche, pas d'arbre")
    p.add_argument("--limite-arbres", type=float,
                   help="altitude (m) au-dessus de laquelle il n'y a plus d'arbres "
                        "(defaut : 78 %% du denivele, a accorder avec SommetDebut)")
    p.add_argument("--altitude-conifere", type=float, nargs=2, default=[45.0, 75.0],
                   metavar=("DEBUT", "FIN"),
                   help="transition chene -> conifere, en metres")
    p.add_argument("--clairieres", type=float, default=0.35,
                   help="part de la surface laissee en clairieres (0 = aucune)")
    p.add_argument("--sortie", help="CSV de sortie (defaut : a cote de la heightmap)")
    a = p.parse_args()

    chemin = Path(a.heightmap)
    infos = json.loads(chemin.with_suffix(".json").read_text(encoding="utf-8"))
    denivele = infos["hauteur"]          # m
    h = lire_png16(chemin)               # 0..1
    taille = h.shape[0]
    alt = h * denivele                   # m, 0 au point le plus bas
    limite = a.limite_arbres if a.limite_arbres is not None else 0.78 * denivele
    c0, c1 = a.altitude_conifere

    # Pente = 1 - Nz, avec 1 pixel = 1 m.
    gy, gx = np.gradient(alt)
    pente = 1.0 - 1.0 / np.sqrt(1.0 + gx ** 2 + gy ** 2)

    # Clairieres : un fBm basse frequence, seuille.
    foret = fbm(taille, seed=a.seed + 1, octaves=3, gain=0.5, lacunarite=2.0, echelle=250.0)
    seuil_clairiere = np.quantile(foret, a.clairieres) if a.clairieres > 0 else -1

    rng = np.random.default_rng(a.seed)
    lignes, carte = [], []
    n = int((taille - 1) / a.espacement)
    for j in range(n):
        for i in range(n):
            x = (i + rng.uniform(0.1, 0.9)) * a.espacement
            y = (j + rng.uniform(0.1, 0.9)) * a.espacement
            c, r = int(x), int(y)
            am, pt = alt[r, c], pente[r, c]
            if pt > a.pente_max or am > limite or foret[r, c] < seuil_clairiere:
                rng.random(), rng.random(), rng.random(), rng.random()  # garde la suite stable
                continue
            proba = a.densite * (1 - pt / a.pente_max) * smoothstep(0, 0.1, foret[r, c] - seuil_clairiere)
            tirage, choix, yaw, ech = rng.random(), rng.random(), rng.uniform(0, 360), rng.uniform(0.8, 1.2)
            if tirage > proba:
                continue
            poids = np.array([
                1.0 - smoothstep(c0, c1, am),                    # chene : en bas
                smoothstep(c0, c1, am),                          # conifere : en haut
                0.25 + 1.5 * pt / a.pente_max,                   # buisson : pentes, lisieres
            ])
            espece = int(np.searchsorted(np.cumsum(poids / poids.sum()), choix))
            espece = min(espece, 2)
            z_cm = (alt[r, c] - denivele / 2) * 100 - 20       # enfonce de 20 cm
            lignes.append([f"A{len(lignes):05d}", espece, round(x * 100, 1), round(y * 100, 1),
                           round(z_cm, 1), round(yaw, 1), round(ech, 3)])
            carte.append((c, r, espece))

    sortie = Path(a.sortie) if a.sortie else chemin.with_name(chemin.stem + "_arbres.csv")
    with open(sortie, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Name", "Espece", "X", "Y", "Z", "Yaw", "Echelle"])
        w.writerows(lignes)

    # Apercu vu de dessus : terrain ombre + points colores par espece.
    ombre = np.clip(0.55 + 0.45 * (gx - gy) / (np.abs(gx - gy).max() + 1e-9) + 0.35 * h, 0, 1)
    img = np.repeat((ombre * 200)[..., None], 3, axis=2)
    couleurs = [(60, 140, 30), (10, 70, 35), (170, 170, 40)]
    for c, r, e in carte:
        img[max(r - 3, 0):r + 4, max(c - 3, 0):c + 4] = couleurs[e]
    rgb = img.astype(np.uint8)
    apercu = sortie.with_suffix(".png")
    ecrire_png_rgb(apercu, rgb)

    comptes = np.bincount([e for _, _, e in carte], minlength=3)
    print(f"{len(lignes)} arbres -> {sortie}")
    print("  " + "  ".join(f"{NOMS[k]}={comptes[k]}" for k in range(3)))
    print(f"  apercu -> {apercu}")


def ecrire_png_rgb(chemin, image):
    """Petit PNG couleur 8 bits (pour l'apercu)."""
    import struct
    hh, ww, _ = image.shape
    brut = b"".join(b"\x00" + ligne.tobytes() for ligne in image)

    def bloc(t, c):
        return struct.pack(">I", len(c)) + t + c + struct.pack(">I", zlib.crc32(t + c) & 0xFFFFFFFF)
    with open(chemin, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + bloc(b"IHDR", struct.pack(">IIBBBBB", ww, hh, 8, 2, 0, 0, 0))
                + bloc(b"IDAT", zlib.compress(brut, 6)) + bloc(b"IEND", b""))


if __name__ == "__main__":
    main()
