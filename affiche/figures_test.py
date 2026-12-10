"""Figures de l'affiche A1 de test, générées à leur taille réelle d'impression.

Lit les résultats dans results/ et écrit dans affiche/fig_test/.
Usage : python affiche/figures_test.py
"""
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "fig_test"
OUT.mkdir(exist_ok=True)

MM = 1 / 25.4
W_HALF = 250 * MM  # largeur d'une figure dans une demi-colonne
H_FIG = 51 * MM

VERT = "#2D6A3E"  # couleur principale de l'affiche
VERT_CLAIR = "#A3C9A8"
BLEU = "#2F5D8A"
VIOLET = "#7A5C99"
GRIS = "#8C8C8C"
ORANGE = "#D9822B"

NOM = {
    "simple_cnn": "CNN simple",
    "mobilenet_v3": "MobileNetV3",
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 17,
    "axes.labelsize": 14,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 15.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "legend.frameon": False,
    "savefig.dpi": 300,
})

ORDRE = ["simple_cnn", "mobilenet_v3", "resnet50", "efficientnet_b0"]


def sauver(fig, nom):
    fig.savefig(OUT / nom, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def labo():
    """AP et F1 sur D-Fire test, moyenne et écart-type sur 3 graines (1 pour CNN simple)."""
    df = pd.read_csv(REPO / "results/phase9/dfire_vs_figlib_summary.csv").set_index("arch").loc[ORDRE]
    fig, ax = plt.subplots(figsize=(W_HALF, H_FIG))
    x = np.arange(len(ORDRE))
    w = 0.38
    ap_err = np.where(df.n_seeds > 1, df.dfire_ap_std, np.nan)
    f1_err = np.where(df.n_seeds > 1, df.dfire_f1_std, np.nan)
    ax.bar(x - w / 2, df.dfire_ap_mean, w, yerr=ap_err, capsize=5, color=VERT, label="AP")
    ax.bar(x + w / 2, df.dfire_f1_mean, w, yerr=f1_err, capsize=5, color=VERT_CLAIR, label="F1 (seuil 0,5)")
    for i, a in enumerate(ORDRE):
        gras = "bold" if a == "efficientnet_b0" else "normal"
        coul = VERT if a == "efficientnet_b0" else "black"
        std_ap = df.dfire_ap_std[a] if df.n_seeds[a] > 1 else 0.0
        std_f1 = df.dfire_f1_std[a] if df.n_seeds[a] > 1 else 0.0
        ax.text(i - w / 2, df.dfire_ap_mean[a] + std_ap + 0.007, f"{df.dfire_ap_mean[a]:.3f}".replace(".", ","),
                ha="center", va="bottom", fontsize=15, fontweight=gras, color=coul)
        ax.text(i + w / 2, df.dfire_f1_mean[a] + std_f1 + 0.007, f"{df.dfire_f1_mean[a]:.3f}".replace(".", ","),
                ha="center", va="bottom", fontsize=15, fontweight=gras, color=coul)
    ax.set_xticks(x, [NOM[a] for a in ORDRE])
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(0.75, 1.04)
    ax.set_yticks([0.80, 0.90, 1.00])
    ax.set_ylabel("Score sur D-Fire test")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    sauver(fig, "labo.png")


def chute():
    """AP D-Fire contre AP FIgLib par architecture."""
    df = pd.read_csv(REPO / "results/phase9/dfire_vs_figlib_summary.csv").set_index("arch").loc[ORDRE]
    summary = json.loads((REPO / "results/phase9/phase9_summary.json").read_text(encoding="utf-8"))
    prevalence = summary["n_after_ignition"] / summary["n_images"]

    fig, ax = plt.subplots(figsize=(W_HALF, H_FIG))
    x = np.arange(len(ORDRE))
    w = 0.38
    d_err = np.where(df.n_seeds > 1, df.dfire_ap_std, np.nan)
    f_err = np.where(df.n_seeds > 1, df.figlib_ap_std, np.nan)
    ax.bar(x - w / 2, df.dfire_ap_mean, w, yerr=d_err, capsize=5, color=VERT, label="D-Fire (test)")
    ax.bar(x + w / 2, df.figlib_ap_mean, w, yerr=f_err, capsize=5, color=ORANGE, label="FIgLib (84 caméras)")
    for i, a in enumerate(ORDRE):
        std_d = df.dfire_ap_std[a] if df.n_seeds[a] > 1 else 0.0
        std_f = df.figlib_ap_std[a] if df.n_seeds[a] > 1 else 0.0
        ax.text(i - w / 2, df.dfire_ap_mean[a] + std_d + 0.018, f"{df.dfire_ap_mean[a]:.2f}".replace(".", ","),
                ha="center", va="bottom", fontsize=15)
        ax.text(i + w / 2, df.figlib_ap_mean[a] + std_f + 0.018, f"{df.figlib_ap_mean[a]:.2f}".replace(".", ","),
                ha="center", va="bottom", fontsize=15, fontweight="bold", color="#8A4A0E")
    ax.axhline(prevalence, color="black", linestyle=":", linewidth=1.3)
    ax.text(3.97, prevalence + 0.015, "hasard", ha="right", va="bottom", fontsize=15)
    ax.set_xlim(-0.6, 4.0)
    ax.set_xticks(x, [NOM[a] for a in ORDRE])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.set_ylabel("AP")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    sauver(fig, "chute.png")


def sites():
    """Expérience par site : sites vus (séquences inédites) et jamais vus après adaptation."""
    d = json.loads((REPO / "results/phase9/unseen_sites_experiment.json").read_text(encoding="utf-8"))
    regimes = [
        ("Sans adaptation\n9 sites inédits", d["figlib_zeroshot_unseen_sites"]),
        ("Adapté (sites vus,\nséq. inédites)", d["figlib_finetuned_seen_sites"]),
        ("Adapté\n9 sites inédits", d["figlib_finetuned_unseen_sites"]),
    ]
    fig, ax = plt.subplots(figsize=(W_HALF, H_FIG))
    x = np.arange(len(regimes))
    w = 0.38
    ap = [r[1]["average_precision"] for r in regimes]
    f1 = [r[1]["f1"] for r in regimes]
    ax.bar(x - w / 2, ap, w, color=VERT, label="AP")
    ax.bar(x + w / 2, f1, w, color=VERT_CLAIR, label="F1 (seuil 0,5)")
    for i in range(len(regimes)):
        gras = "bold" if i > 0 else "normal"
        ax.text(i - w / 2, ap[i] + 0.015, f"{ap[i]:.3f}".replace(".", ","), ha="center", va="bottom", fontsize=15,
                fontweight=gras, color=VERT if i > 0 else "black")
        ax.text(i + w / 2, f1[i] + 0.015, f"{f1[i]:.3f}".replace(".", ","), ha="center", va="bottom", fontsize=15)
    ax.set_xticks(x, [r[0] for r in regimes])
    ax.set_ylim(0, 0.96)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
    ax.set_ylabel("Score FIgLib (graine 42)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    sauver(fig, "sites.png")


def persistance():
    """Déclenchements de fausses alertes par heure selon N, sur 98,6 h sans feu."""
    p = json.loads((REPO / "results/phase8/persistence_results.json").read_text(encoding="utf-8"))
    n_vals = p["n_values"]
    modeles = [
        ("resnet50_s42", "ResNet50 (graine 42)", VIOLET, "-"),
        ("mobilenet_s42", "MobileNetV3 (graine 42)", BLEU, "-"),
        ("effnet_b0_s42", "EfficientNet-B0 (graine 42)", VERT, "-"),
        ("effnet_b0_s2", "EfficientNet-B0 (graine 2)", VERT, "--"),
    ]
    fig, ax = plt.subplots(figsize=(W_HALF, H_FIG))
    for cle, nom, coul, ls in modeles:
        fa = [p["fa_nofire"][cle]["fa_per_hour"][str(n)] for n in n_vals]
        ax.plot(n_vals, fa, marker="o", markersize=8, linewidth=2.6, linestyle=ls, color=coul, label=nom)
    s2 = [p["fa_nofire"]["effnet_b0_s2"]["fa_per_hour"][str(n)] for n in n_vals]
    ax.annotate(f"{s2[0]:.1f}".replace(".", ","), (1, s2[0]), xytext=(-12, -4), textcoords="offset points",
                ha="right", fontsize=15, fontweight="bold", color=VERT)
    ax.annotate(f"{s2[-1]:.1f}".replace(".", ","), (5, s2[-1]), xytext=(14, -4), textcoords="offset points",
                ha="left", fontsize=15, fontweight="bold", color=VERT)
    ax.set_xticks(n_vals, [f"N = {n}" for n in n_vals])
    ax.set_xlim(0.38, 5.65)
    ax.set_ylim(0, 31)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel("Images consécutives exigées avant l'alerte")
    ax.set_ylabel("Déclenchements FA / h")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=14.5, borderaxespad=0.2,
              columnspacing=1.0, handlelength=1.8)
    sauver(fig, "persistance.png")


def photos():
    """Copie ou génère les deux photos d'illustration dans fig_test/."""
    dfire_src = REPO / "data/raw/dfire_full/dataset/D-Fire/test/images/WEB11000.jpg"
    if dfire_src.exists():
        dfire = Image.open(dfire_src).convert("RGB")
        h = 360
        dfire = dfire.resize((round(dfire.width * h / dfire.height), h), Image.LANCZOS)
        dfire.save(OUT / "photo_dfire.png")
    else:
        shutil.copy2(HERE / "fig/photo_dfire.png", OUT / "photo_dfire.png")

    planche_src = REPO / "results/phase9/error_examples_figlib.png"
    if planche_src.exists():
        planche = Image.open(planche_src).convert("RGB")
        figlib = planche.crop((579, 152, 1114, 508))
        h = 360
        figlib = figlib.resize((round(figlib.width * h / figlib.height), h), Image.LANCZOS)
        figlib.save(OUT / "photo_figlib.png")
    else:
        shutil.copy2(HERE / "fig/photo_figlib.png", OUT / "photo_figlib.png")


if __name__ == "__main__":
    labo()
    chute()
    sites()
    persistance()
    photos()
    print("Figures de test écrites dans", OUT)
