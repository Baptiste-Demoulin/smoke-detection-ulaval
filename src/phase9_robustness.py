"""Phase 9 — Robustesse sur caméras jamais vues et test inter-jeux (D-Fire → FIgLib).

Ce module :
1. Télécharge (si besoin) les 150 séquences FIgLib déjà sélectionnées en Phases 7 et 8.
2. Évalue tous les modèles entraînés sur D-Fire (baseline Simple CNN + 3 architectures × 3 seeds)
   image par image sur FIgLib (label 0 si offset < 0, label 1 si offset >= 0).
3. Mesure la dégradation de performance par rapport au test classique D-Fire (metrics.json).
4. Analyse la robustesse par caméra jamais vue, par type de capteur (mobo-c, mobo-m, iqeye),
   par luminosité / heure de la journée, par contraste (brume/nuages) et par âge du panache.
5. Génère tableaux (CSV/JSON) et graphiques dans results/phase9/.

Usage :
    python -m src.phase9_robustness --download
"""
import argparse
import concurrent.futures
import json
import os
import re
import shutil
import tarfile
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.data import IMAGENET_MEAN, IMAGENET_STD, get_transforms
from src.evaluate import compute_metrics
from src.inference_figlib import IMG_EXTENSIONS, parse_offset
from src.models import build_model

BASE_URL = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Tar"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://cdn.hpwren.ucsd.edu/"}

MODEL_SPECS = [
    ("simple_cnn_seed42", "simple_cnn", 42, "results/simple_cnn_seed42"),
    ("mobilenet_v3_seed42", "mobilenet_v3", 42, "results/mobilenet_v3_seed42"),
    ("mobilenet_v3_seed1", "mobilenet_v3", 1, "results/mobilenet_v3_seed1"),
    ("mobilenet_v3_seed2", "mobilenet_v3", 2, "results/mobilenet_v3_seed2"),
    ("resnet50_seed42", "resnet50", 42, "results/resnet50_seed42"),
    ("resnet50_seed1", "resnet50", 1, "results/resnet50_seed1"),
    ("resnet50_seed2", "resnet50", 2, "results/resnet50_seed2"),
    ("efficientnet_b0_seed42", "efficientnet_b0", 42, "results/efficientnet_b0_seed42"),
    ("efficientnet_b0_seed1", "efficientnet_b0", 1, "results/efficientnet_b0_seed1"),
    ("efficientnet_b0_seed2", "efficientnet_b0", 2, "results/efficientnet_b0_seed2"),
]

ARCH_LABELS = {
    "simple_cnn": "Simple CNN",
    "mobilenet_v3": "MobileNetV3",
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
}


# ---------------------------------------------------------------------------
# Utilitaires séquences FIgLib & métadonnées
# ---------------------------------------------------------------------------

def parse_camera_metadata(seq_name: str) -> Dict[str, str]:
    """Extrait camera_id, site_id et camera_type depuis le nom d'une séquence FIgLib."""
    m = re.search(r"([a-z0-9]+-[a-z0-9]+-(?:mobo(?:-[cm])?|iqeye))$", seq_name, re.IGNORECASE)
    camera_id = m.group(1) if m else seq_name.split("_")[-1]
    parts = camera_id.split("-")
    site_id = parts[0] if parts else camera_id
    if "iqeye" in camera_id:
        cam_type = "iqeye"
    elif camera_id.endswith("mobo-c"):
        cam_type = "mobo-c"
    elif camera_id.endswith("mobo-m"):
        cam_type = "mobo-m"
    elif camera_id.endswith("mobo"):
        cam_type = "mobo"
    else:
        cam_type = "autre"
    return {"camera_id": camera_id, "site_id": site_id, "camera_type": cam_type}


def parse_local_hour(filename: str) -> Optional[int]:
    """Extrait l'heure locale approximative (Californie, UTC-7) depuis le timestamp Unix du fichier."""
    stem = Path(filename).stem
    m = re.match(r"^(\d{10})_[+-]\d+$", stem)
    if not m:
        return None
    ts = int(m.group(1))
    # HPWREN est en Californie (PST = UTC-8, PDT = UTC-7). La majorité des feux ont lieu en PDT.
    pacific_approx = timezone(timedelta(hours=-7))
    return datetime.fromtimestamp(ts, tz=pacific_approx).hour


def load_sequence_items(seq_dir: Path) -> List[Tuple[int, Path]]:
    """Retourne [(offset_s, Path), ...] trié chronologiquement pour une séquence."""
    items = []
    for f in seq_dir.iterdir():
        if f.is_file() and f.suffix.lower() in IMG_EXTENSIONS:
            offset = parse_offset(f.name)
            if offset is not None:
                items.append((offset, f))
    items.sort(key=lambda x: x[0])
    return items


def download_one_sequence(name: str, seq_dir: Path) -> Tuple[str, int, str]:
    """Télécharge et extrait une archive .tgz FIgLib si absente."""
    out_dir = seq_dir / name
    if out_dir.is_dir():
        existing = [f for f in out_dir.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTENSIONS]
        if existing:
            return name, len(existing), "cached"

    tgz_path = seq_dir / f"{name}.tgz"
    url = f"{BASE_URL}/{name}.tgz"
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tgz_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        with tarfile.open(tgz_path) as tar:
            top_dirs = {m.name.split("/")[0] for m in tar.getmembers() if m.name}
            tar.extractall(seq_dir)
    finally:
        if tgz_path.exists():
            tgz_path.unlink()

    for d in top_dirs:
        candidate = seq_dir / d
        if candidate.is_dir() and candidate != out_dir and not out_dir.exists():
            candidate.rename(out_dir)
            break

    if not out_dir.is_dir():
        return name, 0, "missing_dir"

    # Remonter les images si elles sont dans un sous-dossier
    if not any(f.is_file() and f.suffix.lower() in IMG_EXTENSIONS for f in out_dir.iterdir()):
        for root, _, files in os.walk(out_dir):
            if any(Path(fn).suffix.lower() in IMG_EXTENSIONS for fn in files):
                img_dir = Path(root)
                for fn in img_dir.iterdir():
                    if fn.is_file():
                        shutil.move(str(fn), str(out_dir / fn.name))
                for sub in list(out_dir.iterdir()):
                    if sub.is_dir():
                        shutil.rmtree(sub)
                break

    n_imgs = len([f for f in out_dir.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTENSIONS])
    return name, n_imgs, "downloaded"


def download_sequences(seq_names: List[str], seq_dir: Path, workers: int = 6) -> None:
    """Télécharge les séquences manquantes en parallèle."""
    seq_dir.mkdir(parents=True, exist_ok=True)
    cached = sum(
        1 for n in seq_names
        if (seq_dir / n).is_dir() and any(f.suffix.lower() in IMG_EXTENSIONS for f in (seq_dir / n).iterdir())
    )
    print(f"Séquences cibles : {len(seq_names)} (déjà en cache : {cached})")
    if cached == len(seq_names):
        return

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_one_sequence, name, seq_dir): name for name in seq_names}
        for fut in concurrent.futures.as_completed(futures):
            name = futures[fut]
            done += 1
            try:
                _, n_imgs, status = fut.result()
                if status != "cached" or done % 25 == 0:
                    print(f"  [{done:3d}/{len(seq_names)}] {name} → {status} ({n_imgs} images)")
            except Exception as exc:
                print(f"  [{done:3d}/{len(seq_names)}] {name} → ERREUR: {exc}")


# ---------------------------------------------------------------------------
# Inférence et caractéristiques d'image
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def run_all_models_inference(
    seq_names: List[str],
    seq_dir: Path,
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 64,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Exécute les 10 modèles sur toutes les séquences en ne chargeant chaque image qu'une fois."""
    resize_tf = T.Resize((img_size, img_size))
    to_tensor_norm = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    models = {}
    for run_id, arch, _, run_dir in MODEL_SPECS:
        ckpt = Path(run_dir) / "best.pt"
        m = build_model(arch, pretrained=False).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()
        models[run_id] = m
        print(f"  Modèle chargé : {run_id} ({arch})")

    rows: List[dict] = []
    time_accum = {run_id: 0.0 for run_id in models}
    total_images = 0

    t_start = time.time()
    for idx, seq_name in enumerate(seq_names, 1):
        s_dir = seq_dir / seq_name
        if not s_dir.is_dir():
            continue
        items = load_sequence_items(s_dir)
        if not items:
            continue
        cam_meta = parse_camera_metadata(seq_name)

        for b_start in range(0, len(items), batch_size):
            batch_items = items[b_start : b_start + batch_size]
            tensors = []
            batch_meta = []
            for offset, path in batch_items:
                with Image.open(path) as im:
                    rgb = resize_tf(im.convert("RGB"))
                arr = np.asarray(rgb, dtype=np.float32)
                # Luminosité perçue (Rec. 601) et contraste (écart-type)
                gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
                tensors.append(to_tensor_norm(rgb))
                batch_meta.append({
                    "sequence": seq_name,
                    "filename": path.name,
                    "rel_path": str(path.relative_to(seq_dir)),
                    "camera_id": cam_meta["camera_id"],
                    "site_id": cam_meta["site_id"],
                    "camera_type": cam_meta["camera_type"],
                    "offset_s": int(offset),
                    "label": int(offset >= 0),
                    "local_hour": parse_local_hour(path.name),
                    "mean_luma": round(float(gray.mean()), 2),
                    "contrast_std": round(float(gray.std()), 2),
                })

            x = torch.stack(tensors).to(device)
            total_images += len(batch_meta)

            preds_batch = {}
            for run_id, model in models.items():
                sync_device(device)
                t0 = time.perf_counter()
                probs = torch.sigmoid(model(x).squeeze(1).float()).cpu().numpy()
                sync_device(device)
                time_accum[run_id] += time.perf_counter() - t0
                preds_batch[run_id] = probs

            for i, meta in enumerate(batch_meta):
                for run_id in models:
                    meta[f"prob_{run_id}"] = round(float(preds_batch[run_id][i]), 6)
                rows.append(meta)

        if idx % 15 == 0 or idx == len(seq_names):
            elapsed = time.time() - t_start
            print(f"  Inférence : {idx}/{len(seq_names)} séquences ({total_images} images) en {elapsed:.1f}s")

    df = pd.DataFrame(rows)
    # Ajouter la moyenne des 3 seeds par architecture (ensembles)
    for arch in ("mobilenet_v3", "resnet50", "efficientnet_b0"):
        cols = [f"prob_{arch}_seed{s}" for s in (42, 1, 2)]
        df[f"prob_{arch}_ens3"] = df[cols].mean(axis=1).round(6)

    ms_per_image = {run_id: round(1000.0 * t / max(total_images, 1), 3) for run_id, t in time_accum.items()}
    return df, ms_per_image


# ---------------------------------------------------------------------------
# Calculs métriques et analyses
# ---------------------------------------------------------------------------

def safe_compute_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """Calcule compute_metrics même si un sous-groupe n'a qu'une seule classe."""
    y = y.astype(int)
    if len(np.unique(y)) < 2:
        pred = (p >= threshold).astype(int)
        tp = int(((y == 1) & (pred == 1)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        return {
            "threshold": float(threshold),
            "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
            "accuracy": float((pred == y).mean()),
            "average_precision": float("nan"),
            "roc_auc": float("nan"),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }
    return compute_metrics(y, p, threshold=threshold)


def build_dfire_vs_figlib_table(df: pd.DataFrame, ms_per_image: Dict[str, float]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare D-Fire (metrics.json) et FIgLib pour les 10 runs et agrège par architecture."""
    y = df["label"].values
    run_rows = []
    for run_id, arch, seed, run_dir in MODEL_SPECS:
        with open(Path(run_dir) / "metrics.json") as f:
            m_dfire = json.load(f)
        d5 = m_dfire["test_at_0.5"]
        val_thr = m_dfire["test_at_val_threshold"]["threshold"]

        p = df[f"prob_{run_id}"].values
        f5 = compute_metrics(y, p, threshold=0.5)
        fv = compute_metrics(y, p, threshold=val_thr)

        run_rows.append({
            "run_id": run_id,
            "arch": arch,
            "arch_label": ARCH_LABELS[arch],
            "seed": seed,
            "dfire_ap": round(d5["average_precision"], 4),
            "dfire_auc": round(d5["roc_auc"], 4),
            "dfire_f1": round(d5["f1"], 4),
            "dfire_precision": round(d5["precision"], 4),
            "dfire_recall": round(d5["recall"], 4),
            "figlib_ap": round(f5["average_precision"], 4),
            "figlib_auc": round(f5["roc_auc"], 4),
            "figlib_f1": round(f5["f1"], 4),
            "figlib_precision": round(f5["precision"], 4),
            "figlib_recall": round(f5["recall"], 4),
            "figlib_tn": f5["tn"],
            "figlib_fp": f5["fp"],
            "figlib_fn": f5["fn"],
            "figlib_tp": f5["tp"],
            "val_thr": round(val_thr, 4),
            "figlib_f1_at_val_thr": round(fv["f1"], 4),
            "figlib_recall_at_val_thr": round(fv["recall"], 4),
            "figlib_precision_at_val_thr": round(fv["precision"], 4),
            "delta_ap": round(f5["average_precision"] - d5["average_precision"], 4),
            "delta_f1": round(f5["f1"] - d5["f1"], 4),
            "delta_auc": round(f5["roc_auc"] - d5["roc_auc"], 4),
            "ms_per_image": ms_per_image.get(run_id),
        })

    df_runs = pd.DataFrame(run_rows)

    # Agrégation par architecture (moyenne ± écart-type sur les seeds)
    agg_rows = []
    metric_cols = [
        "dfire_ap", "dfire_f1", "dfire_auc",
        "figlib_ap", "figlib_f1", "figlib_auc", "figlib_precision", "figlib_recall",
        "delta_ap", "delta_f1", "delta_auc", "ms_per_image",
    ]
    for arch in ("simple_cnn", "mobilenet_v3", "resnet50", "efficientnet_b0"):
        sub = df_runs[df_runs["arch"] == arch]
        row = {"arch": arch, "arch_label": ARCH_LABELS[arch], "n_seeds": len(sub)}
        for col in metric_cols:
            row[f"{col}_mean"] = round(float(sub[col].mean()), 4)
            row[f"{col}_std"] = round(float(sub[col].std(ddof=1)), 4) if len(sub) > 1 else 0.0
        agg_rows.append(row)

    df_agg = pd.DataFrame(agg_rows)
    return df_runs, df_agg


def build_camera_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Calcule les métriques par caméra jamais vue (et par séquence)."""
    eval_cols = [
        ("effnet_s42", "prob_efficientnet_b0_seed42"),
        ("effnet_ens3", "prob_efficientnet_b0_ens3"),
        ("resnet50_s42", "prob_resnet50_seed42"),
        ("mobilenet_s42", "prob_mobilenet_v3_seed42"),
        ("simple_cnn_s42", "prob_simple_cnn_seed42"),
    ]
    rows = []
    for cam_id, grp in df.groupby("camera_id"):
        y = grp["label"].values
        row = {
            "camera_id": cam_id,
            "site_id": grp["site_id"].iloc[0],
            "camera_type": grp["camera_type"].iloc[0],
            "n_sequences": int(grp["sequence"].nunique()),
            "n_images": int(len(grp)),
            "n_before": int((y == 0).sum()),
            "n_after": int((y == 1).sum()),
            "mean_luma": round(float(grp["mean_luma"].mean()), 1),
            "mean_contrast": round(float(grp["contrast_std"].mean()), 1),
        }
        for short_name, col in eval_cols:
            m = safe_compute_metrics(y, grp[col].values, threshold=0.5)
            row[f"{short_name}_ap"] = round(m["average_precision"], 4) if not np.isnan(m["average_precision"]) else None
            row[f"{short_name}_f1"] = round(m["f1"], 4)
            row[f"{short_name}_precision"] = round(m["precision"], 4)
            row[f"{short_name}_recall"] = round(m["recall"], 4)
            row[f"{short_name}_fp_rate"] = round(m["fp"] / max(m["tn"] + m["fp"], 1), 4)
        rows.append(row)

    return pd.DataFrame(rows).sort_values(["n_sequences", "effnet_s42_f1"], ascending=[False, False])


def build_conditions_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Analyse l'impact du type de caméra, luminosité, heure locale, contraste et phase du feu."""
    df = df.copy()

    # Catégories de luminosité
    df["luma_bin"] = pd.cut(
        df["mean_luma"],
        bins=[-1, 60, 140, 260],
        labels=["Sombre / Nuit (<60)", "Normale (60-140)", "Claire / Soleil (>=140)"],
    )
    # Catégories de contraste (faible contraste = brume / ciel uniforme / faible visibilité)
    df["contrast_bin"] = pd.cut(
        df["contrast_std"],
        bins=[-1, 35, 55, 260],
        labels=["Faible contraste (<35)", "Contraste moyen (35-55)", "Fort contraste (>=55)"],
    )

    # Tranche horaire locale (si timestamp disponible)
    def hour_group(h):
        if pd.isna(h):
            return "Inconnue"
        h = int(h)
        if 5 <= h < 11:
            return "Matin (05h-11h)"
        if 11 <= h < 17:
            return "Journée (11h-17h)"
        if 17 <= h < 21:
            return "Soir / Crépuscule (17h-21h)"
        return "Nuit (21h-05h)"

    df["hour_bin"] = df["local_hour"].apply(hour_group)

    models_to_eval = [
        ("simple_cnn_seed42", "prob_simple_cnn_seed42"),
        ("mobilenet_v3_seed42", "prob_mobilenet_v3_seed42"),
        ("resnet50_seed42", "prob_resnet50_seed42"),
        ("efficientnet_b0_seed42", "prob_efficientnet_b0_seed42"),
        ("efficientnet_b0_ens3", "prob_efficientnet_b0_ens3"),
    ]

    rows = []
    dimensions = [
        ("camera_type", "Type de caméra"),
        ("luma_bin", "Luminosité"),
        ("contrast_bin", "Contraste (brume/visibilité)"),
        ("hour_bin", "Heure locale (Californie)"),
    ]
    for col_dim, dim_label in dimensions:
        for val, grp in df.groupby(col_dim, observed=True):
            y = grp["label"].values
            for model_name, prob_col in models_to_eval:
                m = safe_compute_metrics(y, grp[prob_col].values, threshold=0.5)
                rows.append({
                    "dimension": dim_label,
                    "subgroup": str(val),
                    "model": model_name,
                    "n_images": int(len(grp)),
                    "n_sequences": int(grp["sequence"].nunique()),
                    "pct_smoke": round(float(y.mean()), 4),
                    "ap": round(m["average_precision"], 4) if not np.isnan(m["average_precision"]) else None,
                    "auc": round(m["roc_auc"], 4) if not np.isnan(m["roc_auc"]) else None,
                    "f1": round(m["f1"], 4),
                    "precision": round(m["precision"], 4),
                    "recall": round(m["recall"], 4),
                    "fp_rate": round(m["fp"] / max(m["tn"] + m["fp"], 1), 4),
                })

    # Phase temporelle du panache (rappel après éclosion selon le délai, taux FP avant éclosion)
    def offset_phase(off):
        if off < 0:
            return "Avant éclosion (<0s)"
        if off <= 300:
            return "Éclosion précoce (0-5 min)"
        if off <= 900:
            return "Développement (5-15 min)"
        return "Panache établi (>15 min)"

    df["smoke_phase"] = df["offset_s"].apply(offset_phase)
    for val, grp in df.groupby("smoke_phase"):
        y = grp["label"].values
        for model_name, prob_col in models_to_eval:
            pred = (grp[prob_col].values >= 0.5).astype(int)
            pos_rate = float(pred.mean())
            rows.append({
                "dimension": "Phase temporelle",
                "subgroup": str(val),
                "model": model_name,
                "n_images": int(len(grp)),
                "n_sequences": int(grp["sequence"].nunique()),
                "pct_smoke": round(float(y.mean()), 4),
                "ap": None,
                "auc": None,
                "f1": None,
                "precision": None,
                "recall": round(pos_rate, 4) if y[0] == 1 else None,
                "fp_rate": round(pos_rate, 4) if y[0] == 0 else None,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_dfire_vs_figlib(df_agg: pd.DataFrame, out_path: Path) -> None:
    """Graphique comparatif D-Fire (test) vs FIgLib (caméras jamais vues) : AP et F1."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(df_agg))
    width = 0.36

    specs = [
        ("Average Precision (AP)", "dfire_ap", "figlib_ap", axes[0]),
        ("F1-score (seuil 0,5)", "dfire_f1", "figlib_f1", axes[1]),
    ]
    for title, col_d, col_f, ax in specs:
        d_vals = df_agg[f"{col_d}_mean"].values
        d_err = df_agg[f"{col_d}_std"].values
        f_vals = df_agg[f"{col_f}_mean"].values
        f_err = df_agg[f"{col_f}_std"].values

        b1 = ax.bar(x - width / 2, d_vals, width, yerr=d_err, capsize=4, label="D-Fire (test classique)", color="#2b6cb0")
        b2 = ax.bar(x + width / 2, f_vals, width, yerr=f_err, capsize=4, label="FIgLib (caméras jamais vues)", color="#dd6b20")

        for i, (dv, de, fv, fe) in enumerate(zip(d_vals, d_err, f_vals, f_err)):
            ax.text(i - width / 2, dv + de + 0.02, f"{dv:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ax.text(i + width / 2, fv + fe + 0.02, f"{fv:.3f}\n({fv - dv:+.3f})", ha="center", va="bottom", fontsize=8, color="#9c4221")

        ax.set_xticks(x, df_agg["arch_label"].tolist(), rotation=12)
        ax.set_ylim(0, 1.26)
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Phase 9 — Dégradation des performances : D-Fire vs FIgLib (150 séquences, 84 caméras)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_figlib_pr_and_confusion(df: pd.DataFrame, out_path: Path) -> None:
    """Courbes PR inter-jeux sur FIgLib + matrice de confusion pour EfficientNet-B0 (seed 42)."""
    y = df["label"].values
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    curves = [
        ("Simple CNN (seed 42)", "prob_simple_cnn_seed42", "#718096", "--"),
        ("MobileNetV3 (seed 42)", "prob_mobilenet_v3_seed42", "#3182ce", "-"),
        ("ResNet50 (seed 42)", "prob_resnet50_seed42", "#38a169", "-"),
        ("EfficientNet-B0 (seed 42)", "prob_efficientnet_b0_seed42", "#e53e3e", "-"),
        ("EfficientNet-B0 (ens. 3 seeds)", "prob_efficientnet_b0_ens3", "#805ad5", "-."),
    ]
    for label, col, color, ls in curves:
        p = df[col].values
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax1.plot(rec, prec, label=f"{label} (AP={ap:.3f})", color=color, linestyle=ls, linewidth=1.8)

    ax1.axhline(y.mean(), color="black", linestyle=":", linewidth=1, label=f"Aléatoire ({y.mean():.2f})")
    ax1.set_xlabel("Rappel")
    ax1.set_ylabel("Précision")
    ax1.set_title("Courbes Précision-Rappel sur FIgLib (toutes frames)")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, loc="lower left")

    m = compute_metrics(y, df["prob_efficientnet_b0_seed42"].values, threshold=0.5)
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax2.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / cm.sum()
            ax2.text(
                j, i, f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontsize=10,
            )
    ax2.set_xticks([0, 1], ["Pas de fumée (<0s)", "Fumée (>=0s)"])
    ax2.set_yticks([0, 1], ["Pas de fumée (<0s)", "Fumée (>=0s)"])
    ax2.set_xlabel("Prédit (seuil 0,5)")
    ax2.set_ylabel("Réel")
    ax2.set_title(f"Matrice de confusion FIgLib — EfficientNet-B0 s42\nF1={m['f1']:.3f} | P={m['precision']:.3f} | R={m['recall']:.3f}")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_camera_variability(df_cam: pd.DataFrame, out_path: Path) -> None:
    """Visualise la variabilité des performances entre les 84 caméras jamais vues."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panneau 1 : distribution des métriques sur les 84 caméras
    data_box = [
        df_cam["effnet_s42_f1"].dropna().values,
        df_cam["effnet_s42_recall"].dropna().values,
        df_cam["effnet_s42_fp_rate"].dropna().values,
    ]
    bp = ax1.boxplot(
        data_box,
        tick_labels=["F1-score", "Rappel (>=0s)", "Taux FP (<0s)"],
        patch_artist=True,
    )
    for patch, color in zip(bp["boxes"], ["#3182ce", "#38a169", "#e53e3e"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title(f"Dispersion sur les {len(df_cam)} caméras jamais vues\n(EfficientNet-B0 seed 42, seuil 0,5)")
    ax1.grid(axis="y", alpha=0.3)

    # Panneau 2 : caméras avec >= 2 séquences, triées par F1
    multi = df_cam[df_cam["n_sequences"] >= 2].sort_values("effnet_s42_f1")
    if len(multi) > 20:
        # Garder les 10 plus faibles et 10 meilleures pour la lisibilité
        multi = pd.concat([multi.head(10), multi.tail(10)])
        subtitle = "10 caméras les plus difficiles vs 10 meilleures (>=2 séq.)"
    else:
        subtitle = "Caméras avec >=2 séquences"

    y_pos = np.arange(len(multi))
    colors = ["#e53e3e" if v < 0.45 else ("#dd6b20" if v < 0.65 else "#38a169") for v in multi["effnet_s42_f1"]]
    ax2.barh(y_pos, multi["effnet_s42_f1"], color=colors, alpha=0.85)
    labels = [f"{r['camera_id']} ({r['n_sequences']} séq.)" for _, r in multi.iterrows()]
    ax2.set_yticks(y_pos, labels, fontsize=7.5)
    ax2.set_xlim(0, 1.05)
    ax2.set_xlabel("F1-score (EfficientNet-B0 seed 42)")
    ax2.set_title(subtitle)
    ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_limits_analysis(df_cond: pd.DataFrame, out_path: Path) -> None:
    """Graphique 2x2 des limites : type de caméra, luminosité, contraste et âge du panache."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    sub_eff = df_cond[df_cond["model"] == "efficientnet_b0_seed42"]
    sub_res = df_cond[df_cond["model"] == "resnet50_seed42"]

    panels = [
        ("Type de caméra", "ap", "Average Precision (AP)", axes[0, 0]),
        ("Luminosité", "f1", "F1-score (seuil 0,5)", axes[0, 1]),
        ("Contraste (brume/visibilité)", "fp_rate", "Taux de faux positifs (<0s)", axes[1, 0]),
    ]
    for dim_name, metric, ylabel, ax in panels:
        d1 = sub_eff[sub_eff["dimension"] == dim_name]
        d2 = sub_res[sub_res["dimension"] == dim_name]
        cats = d1["subgroup"].tolist()
        x = np.arange(len(cats))
        w = 0.36
        v1 = [0.0 if pd.isna(v) else float(v) for v in d1[metric]]
        v2 = [0.0 if pd.isna(v) else float(v) for v in d2[metric]]
        ax.bar(x - w / 2, v1, w, label="EfficientNet-B0 s42", color="#e53e3e", alpha=0.85)
        ax.bar(x + w / 2, v2, w, label="ResNet50 s42", color="#38a169", alpha=0.85)
        for i, (a, b) in enumerate(zip(v1, v2)):
            ax.text(i - w / 2, a + 0.015, f"{a:.2f}", ha="center", va="bottom", fontsize=8)
            ax.text(i + w / 2, b + 0.015, f"{b:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, cats, rotation=10, fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Impact : {dim_name}")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    # Panneau 4 : phase temporelle du panache (taux de prédiction positive)
    ax4 = axes[1, 1]
    order = ["Avant éclosion (<0s)", "Éclosion précoce (0-5 min)", "Développement (5-15 min)", "Panache établi (>15 min)"]
    for model_name, label, color in [
        ("efficientnet_b0_seed42", "EfficientNet-B0 s42", "#e53e3e"),
        ("resnet50_seed42", "ResNet50 s42", "#38a169"),
        ("mobilenet_v3_seed42", "MobileNetV3 s42", "#3182ce"),
        ("simple_cnn_seed42", "Simple CNN s42", "#718096"),
    ]:
        d_p = df_cond[(df_cond["dimension"] == "Phase temporelle") & (df_cond["model"] == model_name)]
        vals = []
        for ph in order:
            row = d_p[d_p["subgroup"] == ph].iloc[0]
            vals.append(float(row["fp_rate"] if ph.startswith("Avant") else row["recall"]))
        ax4.plot(range(len(order)), vals, marker="o", label=label, color=color, linewidth=1.8)
    ax4.set_xticks(range(len(order)), ["Avant (<0s)\n[Faux positifs]", "0-5 min\n[Rappel]", "5-15 min\n[Rappel]", ">15 min\n[Rappel]"], fontsize=8.5)
    ax4.set_ylim(0, 1.05)
    ax4.set_ylabel("Proportion d'images prédites « fumée »")
    ax4.set_title("Évolution du taux d'alerte avant et après l'éclosion")
    ax4.grid(alpha=0.3)
    ax4.legend(fontsize=8)

    fig.suptitle("Phase 9 — Analyse des facteurs de dégradation et limites sur FIgLib", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_examples(df: pd.DataFrame, seq_dir: Path, out_path: Path) -> None:
    """Sauvegarde une planche de 4 faux positifs et 4 faux négatifs représentatifs sur FIgLib."""
    col = "prob_efficientnet_b0_seed42"
    # Prendre au maximum 1 exemple par séquence pour la diversité des caméras
    fps = (
        df[df["label"] == 0]
        .sort_values(col, ascending=False)
        .drop_duplicates("sequence")
        .head(4)
    )
    fns = (
        df[(df["label"] == 1) & (df["offset_s"] >= 300)]
        .sort_values(col, ascending=True)
        .drop_duplicates("sequence")
        .head(4)
    )

    examples = [("Faux positif (avant éclosion)", fps), ("Faux négatif (fumée manquée)", fns)]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for row_idx, (cat_label, sub) in enumerate(examples):
        for col_idx, (_, r) in enumerate(sub.iterrows()):
            ax = axes[row_idx, col_idx]
            img_path = seq_dir / r["rel_path"]
            with Image.open(img_path) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(
                f"{cat_label}\n{r['camera_id']} | t={r['offset_s']:+d}s\n"
                f"p(effnet)={r[col]:.2f} | lum={r['mean_luma']:.0f}",
                fontsize=8,
            )
            ax.axis("off")

    fig.suptitle("Exemples d'erreurs sur caméras FIgLib jamais vues (EfficientNet-B0 seed 42)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


class _FigLibFrameDataset(Dataset):
    """Dataset PyTorch simple pour le fine-tuning intra-FIgLib par site."""

    def __init__(self, df: pd.DataFrame, seq_dir: Path, transform):
        self.paths = [seq_dir / p for p in df["rel_path"].tolist()]
        self.labels = df["label"].astype(np.float32).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            img = self.transform(im.convert("RGB"))
        return img, torch.tensor(self.labels[idx], dtype=torch.float32)


def run_unseen_sites_experiment(
    df: pd.DataFrame,
    seq_dir: Path,
    out_dir: Path,
    device: torch.device,
    epochs: int = 4,
    batch_size: int = 64,
    img_size: int = 224,
) -> dict:
    """Sépare FIgLib par site (sites vus vs jamais vus) et mesure l'effet du fine-tuning."""
    torch.manual_seed(42)
    np.random.seed(42)

    gss_site = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    seen_idx, unseen_idx = next(gss_site.split(df, groups=df["site_id"]))
    df_seen = df.iloc[seen_idx].reset_index(drop=True)
    df_unseen = df.iloc[unseen_idx].reset_index(drop=True)

    gss_seq = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, val_idx = next(gss_seq.split(df_seen, groups=df_seen["sequence"]))
    df_train = df_seen.iloc[tr_idx].reset_index(drop=True)
    df_val_seen = df_seen.iloc[val_idx].reset_index(drop=True)

    print(
        f"\n=== Expérience intra-FIgLib (split par site) ===\n"
        f"  Train (sites vus)        : {len(df_train)} images | {df_train['sequence'].nunique()} séq. | {df_train['site_id'].nunique()} sites\n"
        f"  Val   (sites vus, inéd.) : {len(df_val_seen)} images | {df_val_seen['sequence'].nunique()} séq. | {df_val_seen['site_id'].nunique()} sites\n"
        f"  Test  (sites jamais vus) : {len(df_unseen)} images | {df_unseen['sequence'].nunique()} séq. | {df_unseen['site_id'].nunique()} sites"
    )

    train_loader = DataLoader(
        _FigLibFrameDataset(df_train, seq_dir, get_transforms(train=True, img_size=img_size)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        persistent_workers=True,
    )
    eval_tf = get_transforms(train=False, img_size=img_size)
    val_loader = DataLoader(
        _FigLibFrameDataset(df_val_seen, seq_dir, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
    )
    unseen_loader = DataLoader(
        _FigLibFrameDataset(df_unseen, seq_dir, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
    )

    model = build_model("efficientnet_b0", pretrained=False).to(device)
    model.load_state_dict(torch.load("results/efficientnet_b0_seed42/best.pt", map_location=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss()

    @torch.no_grad()
    def _eval_loader(loader):
        model.eval()
        ps, ys = [], []
        for x, y in loader:
            logits = model(x.to(device)).squeeze(1)
            ps.append(torch.sigmoid(logits.float()).cpu().numpy())
            ys.append(y.numpy())
        return compute_metrics(np.concatenate(ys), np.concatenate(ps), threshold=0.5)

    best_val_ap, best_state = -1.0, None
    history = []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x).squeeze(1), y)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * len(y)
            n_seen += len(y)
        m_val = _eval_loader(val_loader)
        history.append({
            "epoch": ep,
            "train_loss": round(tot_loss / max(n_seen, 1), 4),
            "val_seen_ap": round(m_val["average_precision"], 4),
            "val_seen_f1": round(m_val["f1"], 4),
            "seconds": round(time.time() - t0, 1),
        })
        print(f"  Époque {ep}/{epochs} | loss={history[-1]['train_loss']:.4f} | val_seen AP={m_val['average_precision']:.4f} F1={m_val['f1']:.4f} ({history[-1]['seconds']}s)")
        if m_val["average_precision"] > best_val_ap:
            best_val_ap = m_val["average_precision"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    m_seen_ft = _eval_loader(val_loader)
    m_unseen_ft = _eval_loader(unseen_loader)
    m_unseen_zeroshot = compute_metrics(df_unseen["label"].values, df_unseen["prob_efficientnet_b0_seed42"].values, threshold=0.5)
    with open("results/efficientnet_b0_seed42/metrics.json", encoding="utf-8") as f:
        m_dfire = json.load(f)["test_at_0.5"]

    res = {
        "split": {
            "n_train_images": int(len(df_train)),
            "n_train_sites": int(df_train["site_id"].nunique()),
            "n_val_seen_images": int(len(df_val_seen)),
            "n_val_seen_sites": int(df_val_seen["site_id"].nunique()),
            "n_test_unseen_images": int(len(df_unseen)),
            "n_test_unseen_sites": int(df_unseen["site_id"].nunique()),
            "unseen_sites_list": sorted(df_unseen["site_id"].unique().tolist()),
        },
        "history": history,
        "dfire_test": m_dfire,
        "figlib_zeroshot_unseen_sites": m_unseen_zeroshot,
        "figlib_finetuned_seen_sites": m_seen_ft,
        "figlib_finetuned_unseen_sites": m_unseen_ft,
    }
    with open(out_dir / "unseen_sites_experiment.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    # Graphique de synthèse : décomposition domain shift vs caméras jamais vues
    regimes = [
        ("D-Fire\n(test classique)", m_dfire),
        ("FIgLib fine-tuné\n(sites vus, séq. inéd.)", m_seen_ft),
        ("FIgLib fine-tuné\n(sites jamais vus)", m_unseen_ft),
        ("D-Fire → FIgLib\n(inter-jeux, sites jamais vus)", m_unseen_zeroshot),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(regimes))
    w = 0.35
    aps = [r[1]["average_precision"] for r in regimes]
    f1s = [r[1]["f1"] for r in regimes]
    ax.bar(x - w / 2, aps, w, label="AP", color="#2b6cb0")
    ax.bar(x + w / 2, f1s, w, label="F1 (seuil 0,5)", color="#38a169")
    for i, (a, f1v) in enumerate(zip(aps, f1s)):
        ax.text(i - w / 2, a + 0.02, f"{a:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(i + w / 2, f1v + 0.02, f"{f1v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x, [r[0] for r in regimes], fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("EfficientNet-B0 : décalage inter-jeux (D-Fire → FIgLib) vs généralisation à des sites jamais vus")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "unseen_sites_comparison.png", dpi=150)
    plt.close(fig)
    print(
        f"  [Test sites jamais vus] Zero-shot D-Fire : AP={m_unseen_zeroshot['average_precision']:.4f} F1={m_unseen_zeroshot['f1']:.4f}\n"
        f"  [Sites vus, séq. inéd.] Fine-tuné FIgLib : AP={m_seen_ft['average_precision']:.4f} F1={m_seen_ft['f1']:.4f}\n"
        f"  [Test sites jamais vus] Fine-tuné FIgLib : AP={m_unseen_ft['average_precision']:.4f} F1={m_unseen_ft['f1']:.4f}"
    )
    return res


# ---------------------------------------------------------------------------
# Point d'entrée principal
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_dir = Path(args.seq_dir)

    with open(args.seq_list_json, encoding="utf-8") as f:
        seq_names = [s["sequence"] for s in json.load(f)["sequences"]]

    if args.download:
        download_sequences(seq_names, seq_dir, workers=args.workers)

    pred_cache = out_dir / "figlib_frame_predictions.csv.gz"
    timing_cache = out_dir / "inference_timing.json"

    if args.reuse_cache and pred_cache.exists() and timing_cache.exists():
        print(f"Chargement du cache : {pred_cache}")
        df = pd.read_csv(pred_cache)
        with open(timing_cache, encoding="utf-8") as f:
            ms_per_image = json.load(f)
    else:
        device = get_device()
        print(f"Appareil d'inférence : {device}")
        df, ms_per_image = run_all_models_inference(
            seq_names, seq_dir, device, img_size=args.img_size, batch_size=args.batch_size
        )
        df.to_csv(pred_cache, index=False, compression="gzip")
        with open(timing_cache, "w", encoding="utf-8") as f:
            json.dump(ms_per_image, f, indent=2)
        print(f"Prédictions sauvegardées : {pred_cache} ({len(df)} images)")

    df_runs, df_agg = build_dfire_vs_figlib_table(df, ms_per_image)
    df_runs.to_csv(out_dir / "dfire_vs_figlib_runs.csv", index=False)
    df_agg.to_csv(out_dir / "dfire_vs_figlib_summary.csv", index=False)

    df_cam = build_camera_analysis(df)
    df_cam.to_csv(out_dir / "figlib_by_camera.csv", index=False)

    df_cond = build_conditions_analysis(df)
    df_cond.to_csv(out_dir / "figlib_by_conditions.csv", index=False)

    plot_dfire_vs_figlib(df_agg, out_dir / "dfire_vs_figlib_comparison.png")
    plot_figlib_pr_and_confusion(df, out_dir / "figlib_pr_and_confusion.png")
    plot_camera_variability(df_cam, out_dir / "performance_by_camera.png")
    plot_limits_analysis(df_cond, out_dir / "limits_analysis.png")
    if any((seq_dir / s).is_dir() for s in seq_names):
        plot_error_examples(df, seq_dir, out_dir / "error_examples_figlib.png")

    site_split_res = None
    if args.run_site_split and any((seq_dir / s).is_dir() for s in seq_names):
        site_split_res = run_unseen_sites_experiment(
            df, seq_dir, out_dir, get_device(), epochs=args.site_epochs, batch_size=args.batch_size, img_size=args.img_size
        )

    summary = {
        "n_sequences": int(df["sequence"].nunique()),
        "n_cameras": int(df["camera_id"].nunique()),
        "n_images": int(len(df)),
        "n_before_ignition": int((df["label"] == 0).sum()),
        "n_after_ignition": int((df["label"] == 1).sum()),
        "architectures": df_agg.to_dict(orient="records"),
        "camera_stats_effnet_s42": {
            "f1_mean": round(float(df_cam["effnet_s42_f1"].mean()), 4),
            "f1_std": round(float(df_cam["effnet_s42_f1"].std()), 4),
            "f1_median": round(float(df_cam["effnet_s42_f1"].median()), 4),
            "f1_min": round(float(df_cam["effnet_s42_f1"].min()), 4),
            "f1_max": round(float(df_cam["effnet_s42_f1"].max()), 4),
            "fp_rate_mean": round(float(df_cam["effnet_s42_fp_rate"].mean()), 4),
            "recall_mean": round(float(df_cam["effnet_s42_recall"].mean()), 4),
        },
        "inference_ms_per_image": ms_per_image,
        "unseen_sites_experiment": site_split_res,
    }
    with open(out_dir / "phase9_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Résumé Phase 9 : D-Fire (test) vs FIgLib (caméras jamais vues) ===")
    cols_show = ["arch_label", "dfire_ap_mean", "figlib_ap_mean", "delta_ap_mean", "dfire_f1_mean", "figlib_f1_mean", "delta_f1_mean", "ms_per_image_mean"]
    print(df_agg[cols_show].to_string(index=False))
    print(f"\nTous les résultats Phase 9 ont été générés dans {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 9 — Robustesse sur caméras jamais vues (FIgLib)")
    ap.add_argument("--seq-dir", default="data/raw/figlib_sequences", help="Dossier des séquences FIgLib")
    ap.add_argument("--seq-list-json", default="results/phase7/figlib_results.json", help="JSON listant les 150 séquences de référence")
    ap.add_argument("--out", default="results/phase9", help="Dossier de sortie des résultats")
    ap.add_argument("--download", action="store_true", help="Télécharger les séquences manquantes depuis HPWREN")
    ap.add_argument("--reuse-cache", action="store_true", help="Réutiliser figlib_frame_predictions.csv.gz si présent")
    ap.add_argument("--run-site-split", action="store_true", help="Exécuter l'expérience intra-FIgLib (sites vus vs jamais vus)")
    ap.add_argument("--site-epochs", type=int, default=4, help="Époques de fine-tuning pour le split par site")
    ap.add_argument("--workers", type=int, default=6, help="Nombre de threads pour le téléchargement")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--img-size", type=int, default=224)
    main(ap.parse_args())
