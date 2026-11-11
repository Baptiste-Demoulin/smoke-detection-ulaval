"""Chargement des données : Dataset PyTorch, transformations et DataLoaders.

Le dossier de données (--root) est celui produit par src.resize_dfire, qui contient
metadata.csv et images/. Sur Kaggle : /kaggle/input/datasets/<utilisateur>/dfire-320
"""
import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(train, img_size=224):
    """Train : augmentations modérées. Val/test : redimensionnement + normalisation seulement."""
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(1.0, 1.9)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
            T.ToTensor(),
            normalize,
        ])
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), normalize])


class SmokeDataset(Dataset):
    """Une image -> (tenseur, label) avec label 1 = fumée, 0 = pas de fumée."""

    def __init__(self, df, root, transform=None, return_meta=False):
        self.df = df.reset_index(drop=True)
        self.root = root
        self.transform = transform
        self.return_meta = return_meta

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.root, row["image_path"])).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(int(row["label"]), dtype=torch.float32)
        if self.return_meta:
            return img, label, {"image_path": row["image_path"], "source": row["source"], "has_fire": int(row["has_fire"])}
        return img, label


def get_dataframes(root, sample=None, seed=0):
    """Lit metadata.csv. `sample` = nombre d'images par split (pour tester vite sur CPU)."""
    df = pd.read_csv(os.path.join(root, "metadata.csv"))
    out = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    if sample:
        out = {s: d.sample(min(sample, len(d)), random_state=seed) for s, d in out.items()}
    return out


def make_loaders(root, batch_size=64, img_size=224, num_workers=2, sample=None, seed=0):
    dfs = get_dataframes(root, sample, seed)
    loaders = {}
    for split, d in dfs.items():
        ds = SmokeDataset(d, root, get_transforms(split == "train", img_size))
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=(split == "train"),
        )
    return loaders


def pos_weight(root):
    """Poids de la classe 'fumée' pour BCEWithLogitsLoss (≈ 1 ici : classes équilibrées)."""
    tr = get_dataframes(root)["train"]
    return torch.tensor(float((tr["label"] == 0).sum() / max((tr["label"] == 1).sum(), 1)))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Test rapide du pipeline de données")
    ap.add_argument("--root", required=True)
    ap.add_argument("--sample", type=int, default=64)
    a = ap.parse_args()
    loaders = make_loaders(a.root, batch_size=16, num_workers=0, sample=a.sample)
    for split, dl in loaders.items():
        x, y = next(iter(dl))
        print(f"{split:5s} batch {tuple(x.shape)}  fumée dans le batch : {int(y.sum())}/{len(y)}  "
              f"moyenne {x.mean():.2f} std {x.std():.2f}")
    print("pos_weight :", float(pos_weight(a.root)))
