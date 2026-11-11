"""Audit de D-Fire : structure, répartition des classes, résolutions, images corrompues, doublons.

Usage (depuis la racine du dépôt) :
    python -m src.audit_dfire
    python -m src.audit_dfire --root data/raw/dfire_full/dataset/D-Fire
"""
import argparse
import hashlib
import os
from collections import Counter

from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SMOKE_ID, FIRE_ID = "0", "1"  # D-Fire : 0 = fumée, 1 = feu


def find_images(root):
    for dirpath, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                yield os.path.join(dirpath, f)


def label_path_for(img_path):
    """Convention YOLO : .../images/x.jpg  ->  .../labels/x.txt"""
    d, f = os.path.split(img_path)
    stem = os.path.splitext(f)[0]
    parent, last = os.path.split(d)
    if last == "images":
        return os.path.join(parent, "labels", stem + ".txt")
    return os.path.join(d, stem + ".txt")


def read_classes(lbl):
    if not os.path.exists(lbl):
        return None  # pas de fichier label
    with open(lbl) as f:
        return {l.split()[0] for l in f if l.strip()}


def main(root):
    cats, sizes, per_dir = Counter(), Counter(), Counter()
    corrupt, missing_lbl, hashes = [], 0, {}
    dups = []
    n = 0
    for p in find_images(root):
        n += 1
        per_dir[os.path.relpath(os.path.dirname(p), root)] += 1
        classes = read_classes(label_path_for(p))
        if classes is None:
            missing_lbl += 1
            classes = set()  # D-Fire peut omettre le .txt pour les images sans objet
        s, fi = SMOKE_ID in classes, FIRE_ID in classes
        cats["fumée+feu" if s and fi else "fumée seule" if s else "feu seul" if fi else "aucun"] += 1
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                sizes[im.size] += 1
        except Exception:
            corrupt.append(p)
        h = hashlib.md5(open(p, "rb").read()).hexdigest()
        if h in hashes:
            dups.append((p, hashes[h]))
        else:
            hashes[h] = p

    print(f"Racine : {root}\nImages trouvées : {n}")
    print("\nImages par dossier :")
    for d, c in per_dir.most_common():
        print(f"  {d}: {c}")
    print("\nCatégories :")
    for k, v in cats.items():
        print(f"  {k}: {v} ({100*v/max(n,1):.1f} %)")
    print(f"\nImages sans fichier label : {missing_lbl}")
    print("\nRésolutions les plus fréquentes :")
    for sz, c in sizes.most_common(8):
        print(f"  {sz[0]}x{sz[1]}: {c}")
    print(f"  ({len(sizes)} résolutions différentes)")
    print(f"\nImages corrompues : {len(corrupt)}")
    for p in corrupt[:10]:
        print("  ", p)
    print(f"Doublons exacts (même contenu) : {len(dups)}")
    for a, b in dups[:10]:
        print("  ", a, "==", b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/dfire_full/dataset")
    main(ap.parse_args().root)
