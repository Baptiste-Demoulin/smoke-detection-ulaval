"""Phase 7 — Détection précoce sur séquences FIgLib (HPWREN).

Protocole :
  - Chaque séquence = un sous-dossier d'images nommées avec leur décalage signé en secondes
    par rapport à l'apparition visible du panache (+00000 = éclosion, -00120 = 2 min avant).
  - On applique le modèle image par image, dans l'ordre chronologique.
  - Délai de détection = décalage de la première image classée « fumée » avec offset >= 0.
  - Taux de détection = proportion de séquences avec au moins une alerte après l'éclosion.
  - Fausses alertes avant = proportion de séquences avec une alerte avant l'éclosion.

Nommage FIgLib : chaque image a un offset signé dans son stem, ex. :
  lp-w-mobo-c+00000.jpg  → offset  0 s  (éclosion)
  lp-w-mobo-c-00120.jpg  → offset -120 s (2 min avant)
  lp-w-mobo-c+00300.jpg  → offset  300 s (5 min après)

Usage (depuis la racine du dépôt) :
    python -m src.inference_figlib \\
        --seq-dir /kaggle/working/figlib_sequences \\
        --model-paths results/efficientnet_b0_seed42/best.pt results/resnet50_seed42/best.pt \\
        --model-names effnet_b0 resnet50 \\
        --model-archs efficientnet_b0 resnet50 \\
        --out results/phase7 \\
        --threshold 0.5
"""
import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from src.data import IMAGENET_MEAN, IMAGENET_STD
from src.models import build_model

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Utilitaires FIgLib
# ---------------------------------------------------------------------------

def parse_offset(filename: str) -> Optional[int]:
    """Extrait le décalage en secondes depuis le nom de fichier FIgLib.

    Cherche le motif [+-]DDDDD en fin de stem :
      lp-w-mobo-c+00000  → 0
      lp-w-mobo-c-00120  → -120
      +00300             → 300
    Retourne None si le format n'est pas reconnu.
    """
    stem = Path(filename).stem
    m = re.search(r"([+-])(\d+)$", stem)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        return sign * int(m.group(2))
    return None


def load_sequence(seq_dir: str) -> List[Tuple[int, str]]:
    """Retourne la liste triée [(offset_s, chemin_absolu), ...] pour une séquence."""
    items = []
    for f in Path(seq_dir).iterdir():
        if f.suffix.lower() in IMG_EXTENSIONS:
            offset = parse_offset(f.name)
            if offset is not None:
                items.append((offset, str(f)))
    items.sort(key=lambda x: x[0])
    return items


# ---------------------------------------------------------------------------
# Inférence
# ---------------------------------------------------------------------------

def get_transform(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


@torch.no_grad()
def infer_sequence(
    model,
    items: List[Tuple[int, str]],
    transform,
    device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inférence sur toutes les images d'une séquence.

    Retourne (offsets, probs) — deux arrays de même longueur, dans l'ordre chronologique.
    """
    model.eval()
    all_offsets: List[int] = []
    all_probs: List[float] = []

    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        imgs = [transform(Image.open(path).convert("RGB")) for _, path in batch]
        x = torch.stack(imgs).to(device)
        logits = model(x).squeeze(1)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        all_offsets.extend(o for o, _ in batch)
        all_probs.extend(probs.tolist())

    return np.array(all_offsets, dtype=float), np.array(all_probs, dtype=float)


# ---------------------------------------------------------------------------
# Métriques de précocité
# ---------------------------------------------------------------------------

def compute_detection_delay(
    offsets: np.ndarray, probs: np.ndarray, threshold: float = 0.5
) -> Optional[float]:
    """Délai de détection en secondes.

    = décalage de la première image avec offset >= 0 et prob >= threshold.
    Retourne None si aucune alerte après l'éclosion.
    """
    mask = (offsets >= 0) & (probs >= threshold)
    if not mask.any():
        return None
    return float(offsets[mask].min())


def has_false_alarm_before(
    offsets: np.ndarray, probs: np.ndarray, threshold: float = 0.5
) -> bool:
    """True si au moins une image avant l'éclosion dépasse le seuil."""
    return bool(((offsets < 0) & (probs >= threshold)).any())


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------

def plot_sequence_scores(
    offsets: np.ndarray,
    probs_dict: Dict[str, np.ndarray],
    threshold: float,
    seq_name: str,
    out_path: str,
) -> None:
    """Graphique : score de fumée au fil du temps pour une séquence."""
    fig, ax = plt.subplots(figsize=(11, 4))

    for name, probs in probs_dict.items():
        ax.plot(offsets, probs, label=name, alpha=0.85, linewidth=1.5)

    ax.axhline(threshold, color="crimson", linestyle="--", linewidth=1.2,
               label=f"seuil ({threshold})")
    ax.axvline(0, color="black", linestyle="-", linewidth=2,
               label="éclosion (0 s)")

    ymin, ymax = -0.03, 1.05
    if len(offsets):
        ax.fill_betweenx([ymin, ymax], float(offsets.min()), 0,
                         alpha=0.07, color="steelblue")
        ax.text(float(offsets.min()) + 1, 0.95, "avant éclosion",
                fontsize=8, color="steelblue")

    ax.set_xlabel("Décalage (secondes depuis l'éclosion)")
    ax.set_ylabel("Score de fumée")
    ax.set_title(f"Séquence : {seq_name}")
    ax.set_ylim(ymin, ymax)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_delay_histogram(
    all_delays: Dict[str, List[float]],
    threshold: float,
    out_path: str,
) -> None:
    """Histogramme des délais de détection par modèle."""
    if not any(v for v in all_delays.values()):
        return

    fig, ax = plt.subplots(figsize=(9, 4))
    for model_name, delays in all_delays.items():
        if delays:
            ax.hist(delays, bins=20, alpha=0.6, label=model_name)

    ax.set_xlabel("Délai de détection (secondes)")
    ax.set_ylabel("Nombre de séquences")
    ax.set_title(f"Distribution des délais de détection (seuil {threshold})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_summary_bar(aggregate: dict, out_path: str) -> None:
    """Graphique à barres : taux de détection et délai moyen par modèle."""
    model_names = list(aggregate.keys())
    detection_rates = [aggregate[m]["detection_rate"] * 100 for m in model_names]
    mean_delays = [aggregate[m]["mean_delay_s"] or 0 for m in model_names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.bar(model_names, detection_rates, color="steelblue", alpha=0.8)
    ax1.set_ylabel("Taux de détection (%)")
    ax1.set_title("Taux de détection")
    ax1.set_ylim(0, 105)
    ax1.tick_params(axis="x", rotation=20)
    for i, v in enumerate(detection_rates):
        ax1.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=9)

    ax2.bar(model_names, mean_delays, color="darkorange", alpha=0.8)
    ax2.set_ylabel("Délai moyen (secondes)")
    ax2.set_title("Délai moyen de détection")
    ax2.tick_params(axis="x", rotation=20)
    for i, v in enumerate(mean_delays):
        ax2.text(i, v + 0.5, f"{v:.0f}s", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Script principal
# ---------------------------------------------------------------------------

def main(a: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Appareil : {device}")
    os.makedirs(a.out, exist_ok=True)

    transform = get_transform(a.img_size)

    # Charger les modèles
    models: Dict[str, torch.nn.Module] = {}
    for path, name, arch in zip(a.model_paths, a.model_names, a.model_archs):
        m = build_model(arch, pretrained=False).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        models[name] = m
        print(f"  Chargé : {name} ({arch}) ← {path}")

    # Lister les séquences
    seq_root = Path(a.seq_dir)
    sequences = sorted(d for d in seq_root.iterdir() if d.is_dir())
    if not sequences:
        print(f"\nAucune séquence (sous-dossier) trouvée dans {a.seq_dir}")
        return
    print(f"\n{len(sequences)} séquence(s) trouvée(s)\n")

    all_results = []
    all_delays: Dict[str, List[float]] = {name: [] for name in models}

    for seq_path in sequences:
        seq_name = seq_path.name
        items = load_sequence(str(seq_path))

        if not items:
            print(f"[{seq_name}] aucune image avec offset valide — ignorée")
            continue

        offsets_arr = np.array([o for o, _ in items], dtype=float)
        n_before = int((offsets_arr < 0).sum())
        n_after = int((offsets_arr >= 0).sum())
        print(f"[{seq_name}]  {len(items)} images | avant éclosion : {n_before} | après : {n_after}")

        probs_dict: Dict[str, np.ndarray] = {}
        seq_result = {
            "sequence": seq_name,
            "n_images": len(items),
            "n_before_ignition": n_before,
            "n_after_ignition": n_after,
            "models": {},
        }

        for model_name, model in models.items():
            offs, probs = infer_sequence(model, items, transform, device, a.batch_size)
            probs_dict[model_name] = probs

            delay = compute_detection_delay(offs, probs, a.threshold)
            fa_before = has_false_alarm_before(offs, probs, a.threshold)

            if delay is not None:
                all_delays[model_name].append(delay)

            seq_result["models"][model_name] = {
                "detected": delay is not None,
                "delay_seconds": delay,
                "false_alarm_before_ignition": fa_before,
                "max_score_before": float(probs[offs < 0].max()) if n_before > 0 else None,
                "max_score_after": float(probs[offs >= 0].max()) if n_after > 0 else None,
            }

            status = f"+{delay:.0f}s" if delay is not None else "non détecté"
            fa_str = "  ⚠ FA avant éclosion" if fa_before else ""
            print(f"  {model_name:35s} → {status}{fa_str}")

        all_results.append(seq_result)

        plot_sequence_scores(
            offs, probs_dict, a.threshold, seq_name,
            os.path.join(a.out, f"{seq_name}_scores.png"),
        )

    # --- Résumé agrégé ---
    print("\n=== Résumé agrégé ===")
    aggregate: Dict[str, dict] = {}

    for model_name in models:
        delays = all_delays[model_name]
        n_total = len(all_results)
        n_det = len(delays)
        n_fa = sum(
            1 for r in all_results
            if r["models"].get(model_name, {}).get("false_alarm_before_ignition", False)
        )

        agg = {
            "n_sequences": n_total,
            "n_detected": n_det,
            "detection_rate": round(n_det / n_total, 4) if n_total > 0 else 0.0,
            "n_false_alarms_before_ignition": n_fa,
            "false_alarm_rate_before": round(n_fa / n_total, 4) if n_total > 0 else 0.0,
            "mean_delay_s": round(float(np.mean(delays)), 1) if delays else None,
            "median_delay_s": round(float(np.median(delays)), 1) if delays else None,
            "min_delay_s": round(float(np.min(delays)), 1) if delays else None,
            "max_delay_s": round(float(np.max(delays)), 1) if delays else None,
        }
        aggregate[model_name] = agg

        det_str = f"{n_det}/{n_total} ({agg['detection_rate']:.0%})"
        delay_str = f"{agg['mean_delay_s']:.0f}s" if agg["mean_delay_s"] is not None else "N/A"
        print(f"  {model_name:35s} : {det_str} | délai moy {delay_str} | FA avant : {n_fa}/{n_total}")

    output = {
        "threshold": a.threshold,
        "n_sequences": len(all_results),
        "aggregate": aggregate,
        "sequences": all_results,
    }
    results_path = os.path.join(a.out, "figlib_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    plot_delay_histogram(all_delays, a.threshold,
                         os.path.join(a.out, "delay_distribution.png"))
    plot_summary_bar(aggregate, os.path.join(a.out, "summary_bar.png"))

    print(f"\nRésultats sauvegardés dans {results_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Phase 7 — Évaluation sur séquences FIgLib",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--seq-dir", required=True,
                    help="Répertoire contenant les sous-dossiers de séquences FIgLib")
    ap.add_argument("--model-paths", nargs="+", required=True,
                    help="Chemins vers les fichiers best.pt")
    ap.add_argument("--model-names", nargs="+", default=None,
                    help="Noms d'affichage (défaut : nom du dossier parent de best.pt)")
    ap.add_argument("--model-archs", nargs="+", default=None,
                    choices=["simple_cnn", "mobilenet_v3", "resnet50", "efficientnet_b0"],
                    help="Architecture pour chaque modèle (défaut : efficientnet_b0 pour tous)")
    ap.add_argument("--out", default="results/phase7",
                    help="Répertoire de sortie pour les résultats et graphiques")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Seuil de décision fumée / pas de fumée")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    a = ap.parse_args()

    if a.model_names is None:
        a.model_names = [Path(p).parent.name for p in a.model_paths]
    if a.model_archs is None:
        a.model_archs = ["efficientnet_b0"] * len(a.model_paths)

    if len(a.model_names) != len(a.model_paths):
        ap.error("--model-names et --model-paths doivent avoir la même longueur")
    if len(a.model_archs) != len(a.model_paths):
        ap.error("--model-archs et --model-paths doivent avoir la même longueur")

    main(a)
