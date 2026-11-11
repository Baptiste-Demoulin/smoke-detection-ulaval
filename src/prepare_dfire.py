"""Construit data/metadata.csv à partir de D-Fire.

Découpage (sans fuite de données) :
- test  : split officiel de D-Fire (dossier test/), déjà découpé par blocs de numéros
          pour chacune des sources (WEB, AoF, PublicDataset).
- val   : tranches contiguës de CHUNK images (par source) tirées au hasard dans train/,
          environ VAL_FRAC du train. Les numéros de D-Fire sont triés par catégorie, donc on
          ne peut pas prendre simplement la fin de chaque source (biais de classe).
- train : le reste, en retirant GAP images de part et d'autre de chaque tranche de validation
          (images voisines quasi identiques, AoF provenant de séquences vidéo).

Usage (depuis la racine du dépôt) :
    python -m src.prepare_dfire
"""
import os
import re

import numpy as np
import pandas as pd

BASE = "data/raw/dfire_full/dataset/D-Fire"
OUTPUT_CSV = "data/metadata.csv"
SMOKE_ID, FIRE_ID = "0", "1"  # D-Fire : 0 = fumée, 1 = feu
VAL_FRAC = 0.15
CHUNK = 100   # taille des tranches contiguës
GAP = 10      # images tampon retirées autour de chaque tranche de validation
N_SEEDS = 200  # tirages testés pour équilibrer la proportion de fumée train/val
IMG_EXT = (".jpg", ".jpeg", ".png")


def read_classes(label_path):
    if not os.path.exists(label_path):
        return set()
    with open(label_path) as f:
        return {line.split()[0] for line in f if line.strip()}


def load_split(official_split):
    rows = []
    img_dir = os.path.join(BASE, official_split, "images")
    lbl_dir = os.path.join(BASE, official_split, "labels")
    for fname in os.listdir(img_dir):
        if not fname.lower().endswith(IMG_EXT):
            continue
        stem = os.path.splitext(fname)[0]
        m = re.match(r"([A-Za-z_]+)(\d+)$", stem)
        source, idx = (m.group(1), int(m.group(2))) if m else ("?", -1)
        classes = read_classes(os.path.join(lbl_dir, stem + ".txt"))
        rows.append({
            "image_path": os.path.join(img_dir, fname),
            "source": source,
            "index": idx,
            "has_smoke": int(SMOKE_ID in classes),
            "has_fire": int(FIRE_ID in classes),
            "official_split": official_split,
        })
    return pd.DataFrame(rows)


def assign(train_df, seed):
    """Attribue train / val / gap à chaque image du train officiel (par tranches contiguës)."""
    rng = np.random.default_rng(seed)
    parts = []
    for source, g in train_df.groupby("source"):
        g = g.sort_values("index").reset_index(drop=True)
        n = len(g)
        n_chunks = int(np.ceil(n / CHUNK))
        val_chunks = rng.choice(n_chunks, size=max(1, round(VAL_FRAC * n_chunks)), replace=False)
        is_val = np.isin(np.arange(n) // CHUNK, val_chunks)
        near_val = np.convolve(is_val.astype(int), np.ones(2 * GAP + 1), mode="same") > 0
        g["split"] = np.where(is_val, "val", np.where(near_val, "gap", "train"))
        parts.append(g)
    return pd.concat(parts)


def main():
    train_df = load_split("train")
    test_df = load_split("test")

    best = None
    for seed in range(N_SEEDS):
        cand = assign(train_df, seed)
        tr, va = cand[cand.split == "train"], cand[cand.split == "val"]
        score = abs(tr.has_smoke.mean() - va.has_smoke.mean())
        if best is None or score < best[0]:
            best = (score, seed, cand)
    _, seed, train_df = best
    print(f"Tirage retenu : seed={seed}")
    train_df = train_df[train_df["split"] != "gap"]  # images tampon retirées
    test_df["split"] = "test"

    df = pd.concat([train_df, test_df]).sort_values(["split", "source", "index"]).reset_index(drop=True)
    df["label"] = df["has_smoke"]  # tâche : fumée (1) / pas de fumée (0)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Index généré : {OUTPUT_CSV} ({len(df)} images)\n")
    print("Par split et label (1 = fumée) :")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print("\nPar split et source :")
    print(df.groupby(["split", "source"]).size().unstack(fill_value=0))
    print("\nProportion de fumée par split :")
    print(df.groupby("split")["label"].mean().round(3))


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    main()
