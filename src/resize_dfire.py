"""Réduit les images de D-Fire et produit un dossier portable (à envoyer sur Kaggle).

Entrée  : data/metadata.csv (généré par src.prepare_dfire)
Sortie  : data/processed/dfire_<taille>/
              images/*.jpg     images réduites (petit côté = --size, jamais agrandies)
              labels/*.txt     labels YOLO d'origine (coordonnées normalisées : toujours valides)
              metadata.csv     chemins RELATIFS au dossier (images/xxx.jpg) + colonne orig_path
          data/processed/dfire_<taille>.zip   (à téléverser sur Kaggle)

Usage (depuis la racine du dépôt) :
    python -m src.resize_dfire              # petit côté = 320 px
    python -m src.resize_dfire --size 448
"""
import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from PIL import Image

QUALITY = 90


def resize_one(args):
    src, dst, size = args
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            scale = size / min(w, h)
            if scale < 1:  # on ne fait que réduire
                im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
            im.save(dst, "JPEG", quality=QUALITY)
        return None
    except Exception as e:  # image illisible : on la signale
        return f"{src}: {e}"


def main(size, meta_csv, out_root):
    df = pd.read_csv(meta_csv)
    out = os.path.join(out_root, f"dfire_{size}")
    img_out, lbl_out = os.path.join(out, "images"), os.path.join(out, "labels")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    names = [os.path.splitext(os.path.basename(p))[0] for p in df["image_path"]]
    assert len(set(names)) == len(names), "noms de fichiers non uniques"
    jobs = [(p, os.path.join(img_out, n + ".jpg"), size) for p, n in zip(df["image_path"], names)]

    with ProcessPoolExecutor() as ex:
        errors = [e for e in ex.map(resize_one, jobs, chunksize=64) if e]
    if errors:
        raise SystemExit(f"{len(errors)} erreurs, par ex. : {errors[:3]}")

    for p, n in zip(df["image_path"], names):  # labels YOLO (petits fichiers texte)
        lbl = os.path.join(os.path.dirname(os.path.dirname(p)), "labels", n + ".txt")
        if os.path.exists(lbl):
            shutil.copy(lbl, os.path.join(lbl_out, n + ".txt"))

    df = df.rename(columns={"image_path": "orig_path"})
    df.insert(0, "image_path", [f"images/{n}.jpg" for n in names])
    df.to_csv(os.path.join(out, "metadata.csv"), index=False)

    total = sum(os.path.getsize(os.path.join(img_out, f)) for f in os.listdir(img_out))
    print(f"{len(df)} images réduites -> {out} ({total / 1e9:.2f} Go d'images)")
    zip_path = shutil.make_archive(out, "zip", root_dir=out)
    print(f"Archive : {zip_path} ({os.path.getsize(zip_path) / 1e9:.2f} Go)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=320, help="taille du petit côté en pixels")
    ap.add_argument("--meta", default="data/metadata.csv")
    ap.add_argument("--out", default="data/processed")
    a = ap.parse_args()
    main(a.size, a.meta, a.out)
