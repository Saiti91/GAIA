r"""
GAIA - Partie 2 : arbres par L-system parametrique + tortue 3D.

1) L-system parametrique
   Un "module" est un symbole avec des parametres, par exemple A(l, w) :
   l = longueur du segment (m), w = rayon de la branche (m).
   A chaque iteration, chaque module est remplace par sa regle de production.
   Les regles sont des fonctions des parametres : c'est ce qui rend le
   L-system "parametrique" (les branches raccourcissent et s'affinent).
   Un peu d'aleatoire (angles) est tire d'un generateur initialise par la
   seed : meme seed => meme arbre.

2) Tortue 3D
   La tortue a une position et un repere (H = devant, L = gauche, U = haut).
       F(l,w)  avance de l en dessinant un cylindre de rayon w
       +(a) -(a)   tourne autour de U  (lacet)
       &(a) ^(a)   tourne autour de L  (tangage : penche / releve)
       /(a) \(a)   tourne autour de H  (roulis)
       [ ]         empile / depile l'etat (debut / fin d'une branche)
   Attention (erreur du cours) : l'angle vient bien du PARAMETRE du module.
   /(137.5) tourne de 137,5 degres, pas de l'angle par defaut.

3) Diametre des branches (modele du tuyau, Leonard de Vinci)
   r_parent^D = somme des r_enfants^D, avec D = 2,5.
   Pour n enfants egaux : r_enfant = r_parent * n^(-1/D).

4) Tropisme : apres chaque F, la direction H est tiree vers un vecteur T
   (la gravite pour les branches du sapin) : les branches retombent.

Sortie : un fichier .glb par espece (glTF binaire, en metres, lu par Unreal),
avec deux materiaux (ecorce, feuillage) et un apercu PNG.

Exemples :
    python lsystem_arbres.py                       # les 3 especes
    python lsystem_arbres.py --espece chene --seed 3
    python lsystem_arbres.py --espece buisson --iterations 2 --chaine
"""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

D_TUYAU = 2.5  # exposant du modele du tuyau


def r_enfant(w, n):
    """Rayon de chacun des n enfants egaux (modele du tuyau)."""
    return w * n ** (-1.0 / D_TUYAU)


# ---------------------------------------------------------------------------
# Les 3 especes : axiome, regles, nombre d'iterations, rendu
# ---------------------------------------------------------------------------
def regles_chene(rng):
    """Feuillu ramifie.
    A(l,w) -> F(l,w) /(137,5+e) [&(a1) A(0,70l, w')] /(120) [&(a2) A(0,70l, w')]
                               /(120) [&(a3) A(0,80l, w')]
    avec w' = w * 3^(-1/D) (3 enfants), a1, a2 ~ 30..45 deg, a3 ~ 5..15 deg.
    """
    def A(l, w):
        w2 = r_enfant(w, 3)
        return [("F", l, w), ("/", 137.5 + rng.uniform(-15, 15)),
                ("[",), ("&", rng.uniform(30, 45)), ("A", l * 0.70, w2), ("]",),
                ("/", 120.0),
                ("[",), ("&", rng.uniform(30, 45)), ("A", l * 0.70, w2), ("]",),
                ("/", 120.0),
                ("[",), ("&", rng.uniform(5, 15)), ("A", l * 0.80, w2), ("]",)]
    return {"A": A}


def regles_conifere(rng):
    """Sapin : un tronc qui pousse par le haut, un verticille de 5 branches
    a chaque iteration. Les branches du bas ont ete reecrites plus souvent,
    donc elles sont plus longues : la forme conique apparait toute seule.
    T(l,w)  -> F(l,w) [&(85) B]x5 (roulis 72 deg) /(36) T(0,94l, 0,9w)
    B(l,w)  -> F(l,w) [+(45) C(0,5l, 0,6w)] [-(45) C(0,5l, 0,6w)] B(0,9l, 0,8w)
    C(l,w)  -> F(l,w) N        (N = touffe d'aiguilles)
    """
    def T(l, w):
        res = [("F", l, w)]
        for _ in range(5):
            res += [("/", 72.0 + rng.uniform(-10, 10)),
                    ("[",), ("&", rng.uniform(80, 95)), ("B", 0.9, 0.05), ("]",)]
        res += [("/", 36.0), ("T", l * 0.94, w * 0.9)]
        return res

    def B(l, w):
        return [("F", l, w),
                ("[",), ("+", 45.0), ("C", l * 0.5, w * 0.6), ("]",),
                ("[",), ("-", 45.0), ("C", l * 0.5, w * 0.6), ("]",),
                ("B", l * 0.9, w * 0.8)]

    def C(l, w):
        return [("F", l, w), ("N",)]

    return {"T": T, "B": B, "C": C}


def regles_buisson(rng):
    """Buisson bas, plusieurs tiges depuis le sol.
    S(l,w)  -> [&(a) A(l,w)] x 5  (roulis 72 deg)
    A(l,w)  -> F(l,w) [+(a) A(0,8l, w')] [-(a) /(90) A(0,8l, w')]
    """
    def S(l, w):
        res = []
        for _ in range(5):
            res += [("/", 72.0 + rng.uniform(-15, 15)),
                    ("[",), ("&", rng.uniform(15, 35)), ("A", l, w), ("]",)]
        return res

    def A(l, w):
        w2 = r_enfant(w, 2)
        return [("F", l, w),
                ("[",), ("+", rng.uniform(20, 40)), ("A", l * 0.8, w2), ("]",),
                ("[",), ("-", rng.uniform(20, 40)), ("/", 90.0), ("A", l * 0.8, w2), ("]",)]

    return {"S": S, "A": A}


ESPECES = {
    "chene": dict(regles=regles_chene, axiome=[("F", 3.0, 0.40), ("A", 3.5, 0.35)],
                  iterations=6, seed=1,
                  feuilles={"A": 0.75}, tropisme=None,
                  ecorce=(0.20, 0.13, 0.08), feuillage=(0.16, 0.32, 0.07)),
    "conifere": dict(regles=regles_conifere, axiome=[("F", 2.0, 0.32), ("T", 1.4, 0.30)],
                     iterations=12, seed=2,
                     feuilles={"N": 0.40, "B": 0.40, "T": 0.6},
                     tropisme=((0.0, 0.0, -1.0), 0.06),
                     ecorce=(0.15, 0.10, 0.07), feuillage=(0.05, 0.18, 0.08)),
    "buisson": dict(regles=regles_buisson, axiome=[("S", 0.6, 0.05)],
                    iterations=5, seed=3,
                    feuilles={"A": 0.25}, tropisme=None,
                    ecorce=(0.22, 0.16, 0.10), feuillage=(0.24, 0.36, 0.09)),
}


# ---------------------------------------------------------------------------
# Reecriture
# ---------------------------------------------------------------------------
def deriver(axiome, regles, iterations):
    chaine = list(axiome)
    for _ in range(iterations):
        nouvelle = []
        for module in chaine:
            regle = regles.get(module[0])
            if regle:
                nouvelle.extend(regle(*module[1:]))
            else:
                nouvelle.append(module)
        chaine = nouvelle
    return chaine


def chaine_lisible(chaine):
    morceaux = []
    for m in chaine:
        if len(m) == 1:
            morceaux.append(m[0])
        else:
            morceaux.append(m[0] + "(" + ",".join(f"{p:.2f}".rstrip("0").rstrip(".")
                                                  for p in m[1:]) + ")")
    return "".join(morceaux)


# ---------------------------------------------------------------------------
# Tortue 3D -> maillage
# ---------------------------------------------------------------------------
def _norm(v):
    return v / np.linalg.norm(v)


def _tourner(a, b, angle_deg):
    """Tourne le couple de vecteurs (a, b) d'un angle dans leur plan."""
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    return a * c + b * s, -a * s + b * c


class Maillage:
    def __init__(self):
        self.pos, self.nor, self.idx = [], [], []

    def anneau(self, centre, L, U, rayon, cotes):
        debut = len(self.pos)
        for k in range(cotes):
            t = 2 * math.pi * k / cotes
            n = L * math.cos(t) + U * math.sin(t)
            self.pos.append(centre + n * rayon)
            self.nor.append(n)
        return debut

    def relier(self, i0, i1, cotes):
        for k in range(cotes):
            a, b = i0 + k, i0 + (k + 1) % cotes
            c, d = i1 + k, i1 + (k + 1) % cotes
            self.idx += [a, b, d, a, d, c]

    def boule(self, centre, rayon, H):
        """Touffe de feuillage : icosaedre, un peu aplati le long de H."""
        p = (1 + 5 ** 0.5) / 2
        sommets = np.array([[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0],
                            [0, -1, p], [0, 1, p], [0, -1, -p], [0, 1, -p],
                            [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]], float)
        sommets /= np.linalg.norm(sommets[0])
        faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
                 (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
                 (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
                 (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
        debut = len(self.pos)
        for s in sommets:
            self.pos.append(centre + s * rayon)
            self.nor.append(s)
        self.idx += [debut + i for f in faces for i in f]

    def tableaux(self):
        return (np.array(self.pos, np.float32), np.array(self.nor, np.float32),
                np.array(self.idx, np.uint32))


def interpreter(chaine, feuilles, tropisme):
    ecorce, feuillage = Maillage(), Maillage()
    pos = np.zeros(3)
    H = np.array([0.0, 0.0, 1.0])
    L = np.array([0.0, 1.0, 0.0])
    U = np.cross(H, L)
    pile = []
    segments = 0
    for m in chaine:
        s = m[0]
        if s == "F":
            l, w = m[1], m[2]
            cotes = 7 if w > 0.08 else 5
            i0 = ecorce.anneau(pos, L, U, w, cotes)
            pos = pos + H * l
            if tropisme is not None:
                T, e = np.array(tropisme[0]), tropisme[1]
                H = _norm(H + e * (T - np.dot(T, H) * H))
                L = _norm(L - np.dot(L, H) * H)
                U = np.cross(H, L)
            i1 = ecorce.anneau(pos, L, U, w * 0.85, cotes)
            ecorce.relier(i0, i1, cotes)
            segments += 1
        elif s == "+":
            H, L = _tourner(H, L, m[1])
        elif s == "-":
            H, L = _tourner(H, L, -m[1])
        elif s == "&":
            H, U = _tourner(H, U, m[1])
        elif s == "^":
            H, U = _tourner(H, U, -m[1])
        elif s == "\\":
            L, U = _tourner(L, U, m[1])
        elif s == "/":
            L, U = _tourner(L, U, -m[1])
        elif s == "[":
            pile.append((pos.copy(), H.copy(), L.copy(), U.copy()))
        elif s == "]":
            pos, H, L, U = pile.pop()
        if s in feuilles:
            feuillage.boule(pos, feuilles[s], H)
    return ecorce, feuillage, segments


# ---------------------------------------------------------------------------
# Export glTF binaire (.glb)
# ---------------------------------------------------------------------------
def ecrire_glb(chemin, primitives):
    """primitives = liste de (nom_materiau, couleur_rgb, pos, nor, idx), en Z-haut.
    glTF est en Y-haut : (x, y, z) -> (x, z, -y)."""
    binaire = bytearray()
    vues, accesseurs, prims, materiaux = [], [], [], []

    def ajouter(tableau, cible, type_, composant, minmax=False):
        while len(binaire) % 4:
            binaire.append(0)
        decalage = len(binaire)
        binaire.extend(tableau.tobytes())
        vues.append(dict(buffer=0, byteOffset=decalage, byteLength=tableau.nbytes,
                         target=cible))
        acc = dict(bufferView=len(vues) - 1, componentType=composant,
                   count=len(tableau), type=type_)
        if minmax:
            acc["min"] = tableau.min(axis=0).tolist()
            acc["max"] = tableau.max(axis=0).tolist()
        accesseurs.append(acc)
        return len(accesseurs) - 1

    for nom, couleur, pos, nor, idx in primitives:
        if len(idx) == 0:
            continue
        p = np.ascontiguousarray(np.stack([pos[:, 0], pos[:, 2], -pos[:, 1]], 1), np.float32)
        n = np.ascontiguousarray(np.stack([nor[:, 0], nor[:, 2], -nor[:, 1]], 1), np.float32)
        a_pos = ajouter(p, 34962, "VEC3", 5126, minmax=True)
        a_nor = ajouter(n, 34962, "VEC3", 5126)
        a_idx = ajouter(idx, 34963, "SCALAR", 5125)
        materiaux.append(dict(name=nom, pbrMetallicRoughness=dict(
            baseColorFactor=list(couleur) + [1.0], metallicFactor=0.0,
            roughnessFactor=0.9)))
        prims.append(dict(attributes=dict(POSITION=a_pos, NORMAL=a_nor),
                          indices=a_idx, material=len(materiaux) - 1))

    while len(binaire) % 4:
        binaire.append(0)
    gltf = dict(asset=dict(version="2.0", generator="GAIA lsystem_arbres.py"),
                scene=0, scenes=[dict(nodes=[0])],
                nodes=[dict(mesh=0, name=Path(chemin).stem)],
                meshes=[dict(name=Path(chemin).stem, primitives=prims)],
                materials=materiaux, accessors=accesseurs, bufferViews=vues,
                buffers=[dict(byteLength=len(binaire))])
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    with open(chemin, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binaire)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(binaire), 0x004E4942) + bytes(binaire))


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def generer(nom, seed=None, iterations=None, dossier=Path("."), afficher_chaine=False):
    esp = ESPECES[nom]
    seed = esp["seed"] if seed is None else seed
    iterations = esp["iterations"] if iterations is None else iterations
    rng = np.random.default_rng(seed)
    chaine = deriver(esp["axiome"], esp["regles"](rng), iterations)
    if afficher_chaine:
        print(chaine_lisible(chaine))
    ecorce, feuillage, segments = interpreter(chaine, esp["feuilles"], esp["tropisme"])
    pe, ne, ie = ecorce.tableaux()
    pf, nf, i_f = feuillage.tableaux()
    chemin = Path(dossier) / f"SM_{nom.capitalize()}.glb"
    ecrire_glb(chemin, [("M_Ecorce", esp["ecorce"], pe, ne, ie),
                        ("M_Feuillage", esp["feuillage"], pf, nf, i_f)])
    hauteur = max(pe[:, 2].max(), pf[:, 2].max() if len(pf) else 0)
    triangles = (len(ie) + len(i_f)) // 3
    print(f"{nom:9s} seed={seed} iterations={iterations} modules={len(chaine)} "
          f"segments={segments} triangles={triangles} hauteur={hauteur:.1f} m -> {chemin}")
    return dict(pe=pe, ie=ie, pf=pf, i_f=i_f, esp=esp)


def main():
    parser = argparse.ArgumentParser(description="GAIA - arbres par L-system parametrique")
    parser.add_argument("--espece", choices=sorted(ESPECES) + ["toutes"], default="toutes")
    parser.add_argument("--seed", type=int, help="graine (sinon celle de l'espece)")
    parser.add_argument("--iterations", type=int, help="nombre de reecritures")
    parser.add_argument("--dossier", default="arbres", help="dossier de sortie")
    parser.add_argument("--chaine", action="store_true",
                        help="affiche la chaine derivee (a utiliser avec peu d'iterations)")
    args = parser.parse_args()
    Path(args.dossier).mkdir(parents=True, exist_ok=True)
    noms = sorted(ESPECES) if args.espece == "toutes" else [args.espece]
    for nom in noms:
        generer(nom, args.seed, args.iterations, args.dossier, args.chaine)


if __name__ == "__main__":
    main()
