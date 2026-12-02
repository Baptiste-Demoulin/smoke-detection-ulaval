"""Génération des graphiques haute résolution (300 DPI) pour l'affiche A0 du projet.

Produit 5 figures harmonisées dans results/poster_figures/ couvrant l'ensemble du projet :
1. fig1_dfire_benchmark.png        — Phases 3–5 : Benchmark D-Fire (AP, F1, paramètres, latence)
2. fig2_pr_and_hardneg.png         — Phases 5–6 : Courbes PR D-Fire + effet Hard Negatives
3. fig3_figlib_persistence.png     — Phases 7–8 : Règle de persistance sur FIgLib (FA/h & compromis)
4. fig4_robustness_domain_shift.png — Phase 9 : Dégradation D-Fire → FIgLib & split sites jamais vus
5. fig5_limits_and_sequence.png    — Phase 9 : Limites terrain & exemple de séquence temporelle

Usage :
    python -m src.generate_poster_figures
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

OUT_DIR = Path("results/poster_figures")

# Style global adapté à une affiche A0 (polices lisibles à distance)
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 14.5,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = {
    "simple_cnn": "#64748b",
    "mobilenet_v3": "#2563eb",
    "resnet50": "#059669",
    "efficientnet_b0": "#dc2626",
    "ens": "#7c3aed",
}


def fig1_dfire_benchmark() -> None:
    """Phases 3–5 : Comparaison AP / F1 (3 seeds) et compromis précision / taille / latence."""
    df_agg = pd.read_csv("results/phase9/dfire_vs_figlib_summary.csv")
    params_m = {
        "simple_cnn": 0.39,
        "mobilenet_v3": 4.20,
        "resnet50": 23.51,
        "efficientnet_b0": 4.01,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(df_agg))
    w = 0.35

    ap_m, ap_s = df_agg["dfire_ap_mean"].values, df_agg["dfire_ap_std"].values
    f1_m, f1_s = df_agg["dfire_f1_mean"].values, df_agg["dfire_f1_std"].values

    ax1.bar(x - w / 2, ap_m, w, yerr=ap_s, capsize=4, label="Average Precision (AP)", color="#1d4ed8")
    ax1.bar(x + w / 2, f1_m, w, yerr=f1_s, capsize=4, label="F1-score (seuil 0,5)", color="#0d9488")

    for i, (am, as_, fm, fs_) in enumerate(zip(ap_m, ap_s, f1_m, f1_s)):
        ax1.text(i - w / 2, am + as_ + 0.015, f"{am:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax1.text(i + w / 2, fm + fs_ + 0.015, f"{fm:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax1.set_xticks(x, df_agg["arch_label"].tolist())
    ax1.set_ylim(0.5, 1.12)
    ax1.set_ylabel("Score sur D-Fire test (4 306 images)")
    ax1.set_title("Performances sur D-Fire (moyenne ± écart-type, 3 seeds)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", frameon=True)

    # Panneau 2 : Compromis Paramètres (M) vs F1 D-Fire, taille = vitesse MPS
    for _, row in df_agg.iterrows():
        arch = row["arch"]
        p_m = params_m[arch]
        ms = row["ms_per_image_mean"]
        ax2.scatter(
            p_m, row["dfire_f1_mean"],
            s=420, color=PALETTE[arch], alpha=0.88, edgecolors="white", linewidth=2, zorder=4
        )
        dx = 0.9 if p_m < 10 else -5.5
        dy = -0.015 if arch == "mobilenet_v3" else (0.008 if arch == "efficientnet_b0" else -0.012)
        ax2.annotate(
            f"{row['arch_label']}\n({p_m:.1f} M | {ms:.2f} ms/img)",
            xy=(p_m, row["dfire_f1_mean"]),
            xytext=(p_m + dx, row["dfire_f1_mean"] + dy),
            fontsize=9.5, fontweight="bold", color=PALETTE[arch],
        )

    ax2.set_xlim(-1.5, 27.5)
    ax2.set_ylim(0.80, 0.97)
    ax2.set_xlabel("Nombre de paramètres (millions)")
    ax2.set_ylabel("F1-score moyen (D-Fire test)")
    ax2.set_title("Compromis précision / compacité / latence (MPS)")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_dfire_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_pr_and_hardneg() -> None:
    """Phases 5–6 : Courbes PR D-Fire + impact de la pondération Hard Negatives."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    runs = [
        ("Simple CNN (seed 42)", "results/simple_cnn_seed42/test_predictions.csv", PALETTE["simple_cnn"], "--"),
        ("MobileNetV3 (seed 42)", "results/mobilenet_v3_seed42/test_predictions.csv", PALETTE["mobilenet_v3"], "-"),
        ("ResNet50 (seed 42)", "results/resnet50_seed42/test_predictions.csv", PALETTE["resnet50"], "-"),
        ("EfficientNet-B0 (seed 42)", "results/efficientnet_b0_seed42/test_predictions.csv", PALETTE["efficientnet_b0"], "-"),
    ]
    for label, path, color, ls in runs:
        d = pd.read_csv(path)
        y, p = d["label"].values, d["prob_smoke"].values
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax1.plot(rec, prec, label=f"{label} (AP = {ap:.3f})", color=color, linestyle=ls, linewidth=2.2)

    ax1.set_xlabel("Rappel")
    ax1.set_ylabel("Précision")
    ax1.set_title("Courbes Précision-Rappel sur D-Fire test")
    ax1.set_xlim(0, 1.01)
    ax1.set_ylim(0.45, 1.03)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", frameon=True)

    # Panneau 2 : Phase 6 — Expériences Hard Negatives (EfficientNet-B0)
    df_p6 = pd.read_csv("results/phase_6/comparaison_finale_phase6.csv")
    labels = ["EfficientNet-B0\ninitial", "Hard Negatives\nx2", "Hard Negatives\nx3"]
    x = np.arange(len(df_p6))
    w = 0.34
    fps = df_p6["FP"].values
    fns = df_p6["FN"].values
    f1s = df_p6["F1"].values

    ax2.bar(x - w / 2, fns, w, label="Faux négatifs (fumées manquées)", color="#dc2626", alpha=0.88)
    ax2.bar(x + w / 2, fps, w, label="Faux positifs (fausses alertes)", color="#f59e0b", alpha=0.88)

    for i, (fn, fp, f1) in enumerate(zip(fns, fps, f1s)):
        ax2.text(i - w / 2, fn + 3, f"{fn}", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#991b1b")
        ax2.text(i + w / 2, fp + 3, f"{fp}", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#92400e")
        ax2.text(i, max(fn, fp) + 17, f"F1 = {f1:.4f}", ha="center", va="bottom", fontsize=9.5,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#f1f5f9", edgecolor="#cbd5e1"))

    ax2.set_xticks(x, labels)
    ax2.set_ylim(0, 185)
    ax2.set_ylabel("Nombre d'erreurs sur D-Fire test (4 306 images)")
    ax2.set_title("Phase 6 — Pondération des négatifs difficiles (seuil 0,5)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_pr_and_hardneg.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_figlib_persistence() -> None:
    """Phases 7–8 : Règle de persistance sur 150 séquences FIgLib (FA/h et compromis)."""
    with open("results/phase8/persistence_results.json", encoding="utf-8") as f:
        p8 = json.load(f)

    n_vals = p8["n_values"]
    models = [
        ("effnet_b0_s42", "EfficientNet-B0 (s42)", "#dc2626", "-"),
        ("effnet_b0_s2", "EfficientNet-B0 (s2)", "#f97316", "--"),
        ("resnet50_s42", "ResNet50 (s42)", "#059669", "-"),
        ("mobilenet_s42", "MobileNetV3 (s42)", "#2563eb", "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panneau 1 : FA/heure sur 98,6 h sans feu
    end_offsets = {"effnet_b0_s42": 0.45, "effnet_b0_s2": -0.55, "resnet50_s42": 0.45, "mobilenet_s42": -0.55}
    for m_key, label, color, ls in models:
        fa_h = [p8["fa_nofire"][m_key]["fa_per_hour"][str(n)] for n in n_vals]
        ax1.plot(n_vals, fa_h, marker="o", markersize=7, linewidth=2.3, linestyle=ls, color=color, label=label)
        ax1.text(n_vals[0] - 0.1, fa_h[0], f"{fa_h[0]:.1f}", ha="right", va="center", fontsize=9, color=color, fontweight="bold")
        ax1.text(n_vals[-1] + 0.1, fa_h[-1] + end_offsets[m_key], f"{fa_h[-1]:.1f}", ha="left", va="center", fontsize=9, color=color, fontweight="bold")

    ax1.set_xticks(n_vals, [f"N = {n}" for n in n_vals])
    ax1.set_xlim(0.45, 5.65)
    ax1.set_ylim(0, 32)
    ax1.set_xlabel("Frames consécutives requises (règle de persistance N)")
    ax1.set_ylabel("Fausses alertes / heure (98,6 h sans feu)")
    ax1.set_title("Phase 8 — Réduction des fausses alertes par la persistance")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", frameon=True)

    # Panneau 2 : Compromis Taux de détection (%) vs Taux de FA avant éclosion (%)
    for m_key, label, color, ls in models:
        xs = [p8["results_by_N"][str(n)][m_key]["fa_rate_before"] * 100 for n in n_vals]
        ys = [p8["results_by_N"][str(n)][m_key]["detection_rate"] * 100 for n in n_vals]
        ax2.plot(xs, ys, marker="o", markersize=7, linewidth=2.2, linestyle=ls, color=color, label=label)
        for n, xv, yv in zip(n_vals, xs, ys):
            if n in (1, 5):
                dy = -10 if (m_key == "resnet50_s42" and n == 1) else 4
                ax2.annotate(f"N={n}", (xv, yv), xytext=(5, dy), textcoords="offset points", fontsize=8.5, color=color, fontweight="bold")

    ax2.set_xlabel("Séquences avec fausse alerte avant éclosion (%)")
    ax2.set_ylabel("Taux de détection des feux (%)")
    ax2.set_title("Phases 7–8 — Compromis détection / fausses alertes (150 séq.)")
    ax2.set_xlim(27, 64)
    ax2.set_ylim(40, 80)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_figlib_persistence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_robustness_domain_shift() -> None:
    """Phase 9 : Dégradation D-Fire → FIgLib + split strict par site sur FIgLib."""
    df_agg = pd.read_csv("results/phase9/dfire_vs_figlib_summary.csv")
    with open("results/phase9/unseen_sites_experiment.json", encoding="utf-8") as f:
        site_res = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panneau 1 : D-Fire test vs FIgLib (84 caméras jamais vues) — AP
    x = np.arange(len(df_agg))
    w = 0.35
    d_ap, d_std = df_agg["dfire_ap_mean"].values, df_agg["dfire_ap_std"].values
    f_ap, f_std = df_agg["figlib_ap_mean"].values, df_agg["figlib_ap_std"].values

    ax1.bar(x - w / 2, d_ap, w, yerr=d_std, capsize=4, label="D-Fire (test classique)", color="#1d4ed8")
    ax1.bar(x + w / 2, f_ap, w, yerr=f_std, capsize=4, label="FIgLib (84 caméras jamais vues)", color="#ea580c")
    for i, (da, ds, fa, fs) in enumerate(zip(d_ap, d_std, f_ap, f_std)):
        ax1.text(i - w / 2, da + ds + 0.015, f"{da:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax1.text(i + w / 2, fa + fs + 0.015, f"{fa:.3f}\n({fa - da:+.2f})", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#9a3412")

    ax1.set_xticks(x, df_agg["arch_label"].tolist())
    ax1.set_ylim(0, 1.25)
    ax1.set_ylabel("Average Precision (AP)")
    ax1.set_title("Test inter-jeux : dégradation D-Fire → FIgLib")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", frameon=True)

    # Panneau 2 : Décomposition domain shift vs caméras jamais vues (EfficientNet-B0 s42)
    regimes = [
        ("D-Fire\n(test classique)", site_res["dfire_test"]),
        ("D-Fire → FIgLib\n(9 sites jamais vus)", site_res["figlib_zeroshot_unseen_sites"]),
        ("FIgLib fine-tuné\n(sites vus, séq. inéd.)", site_res["figlib_finetuned_seen_sites"]),
        ("FIgLib fine-tuné\n(9 sites jamais vus)", site_res["figlib_finetuned_unseen_sites"]),
    ]
    x2 = np.arange(len(regimes))
    aps = [r[1]["average_precision"] for r in regimes]
    f1s = [r[1]["f1"] for r in regimes]

    ax2.bar(x2 - w / 2, aps, w, label="AP", color="#1d4ed8")
    ax2.bar(x2 + w / 2, f1s, w, label="F1 (seuil 0,5)", color="#059669")
    for i, (a, f1v) in enumerate(zip(aps, f1s)):
        ax2.text(i - w / 2, a + 0.015, f"{a:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax2.text(i + w / 2, f1v + 0.015, f"{f1v:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax2.set_xticks(x2, [r[0] for r in regimes], fontsize=9.5)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Score (EfficientNet-B0 seed 42)")
    ax2.set_title("Split par site : effet du domain shift vs sites inédits")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_robustness_domain_shift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig5_limits_and_sequence() -> None:
    """Phase 9 : Limites terrain (capteur/heure/taille) + exemple temporel FIgLib."""
    df_cond = pd.read_csv("results/phase9/figlib_by_conditions.csv")
    df_pred = pd.read_csv("results/phase9/figlib_frame_predictions.csv.gz")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panneau 1 : Comparaison ciblée des facteurs limitants (EfficientNet-B0 s42 vs ResNet50 s42)
    items = [
        ("Type de caméra", "mobo-c", "Caméras couleur\n(mobo-c)", "recall"),
        ("Type de caméra", "mobo-m", "Monochromes\n(mobo-m)", "recall"),
        ("Heure locale (Californie)", "Journée (11h-17h)", "Journée\n(11h-17h)", "ap"),
        ("Heure locale (Californie)", "Matin (05h-11h)", "Matin / brume\n(05h-11h)", "ap"),
        ("Heure locale (Californie)", "Nuit (21h-05h)", "Nuit\n(21h-05h)", "recall"),
    ]
    eff_vals, res_vals, xlabels = [], [], []
    for dim, sub, lbl, metric in items:
        v_e = df_cond[(df_cond["dimension"] == dim) & (df_cond["subgroup"] == sub) & (df_cond["model"] == "efficientnet_b0_seed42")][metric].iloc[0]
        v_r = df_cond[(df_cond["dimension"] == dim) & (df_cond["subgroup"] == sub) & (df_cond["model"] == "resnet50_seed42")][metric].iloc[0]
        eff_vals.append(float(v_e))
        res_vals.append(float(v_r))
        metric_tag = "AP" if metric == "ap" else "Rappel"
        xlabels.append(f"{lbl}\n[{metric_tag}]")

    x = np.arange(len(items))
    w = 0.35
    ax1.bar(x - w / 2, eff_vals, w, label="EfficientNet-B0 (s42)", color=PALETTE["efficientnet_b0"], alpha=0.88)
    ax1.bar(x + w / 2, res_vals, w, label="ResNet50 (s42)", color=PALETTE["resnet50"], alpha=0.88)
    for i, (ve, vr) in enumerate(zip(eff_vals, res_vals)):
        ax1.text(i - w / 2, ve + 0.015, f"{ve:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax1.text(i + w / 2, vr + 0.015, f"{vr:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax1.set_xticks(x, xlabels, fontsize=9)
    ax1.set_ylim(0, 0.80)
    ax1.set_ylabel("Score sur FIgLib (seuil 0,5 pour le rappel)")
    ax1.set_title("Limites terrain : capteur, heure et conditions visuelles")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", frameon=True)

    # Panneau 2 : Séquence temporelle réelle (20200905_ValleyFire_pi-w-mobo-c)
    seq = df_pred[df_pred["sequence"] == "20200905_ValleyFire_pi-w-mobo-c"].sort_values("offset_s")
    t_min = seq["offset_s"].values / 60.0
    for col, label, color in [
        ("prob_efficientnet_b0_seed42", "EfficientNet-B0 (s42)", PALETTE["efficientnet_b0"]),
        ("prob_resnet50_seed42", "ResNet50 (s42)", PALETTE["resnet50"]),
        ("prob_mobilenet_v3_seed42", "MobileNetV3 (s42)", PALETTE["mobilenet_v3"]),
    ]:
        ax2.plot(t_min, seq[col].values, label=label, color=color, linewidth=2.0, alpha=0.9)

    ax2.axvline(0, color="black", linewidth=2, label="Éclosion (t = 0 min)")
    ax2.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1.3, label="Seuil (0,5)")
    ax2.axvspan(t_min.min(), 0, color="#3b82f6", alpha=0.07)
    ax2.text(t_min.min() + 1.5, 1.06, "Avant éclosion (pas de feu)", fontsize=9, color="#1d4ed8", fontweight="bold")
    ax2.text(1.5, 1.06, "Après éclosion (panache visible)", fontsize=9, color="#991b1b", fontweight="bold")

    ax2.set_xlabel("Temps relatif à l'éclosion (minutes)")
    ax2.set_ylabel("Score de fumée prédit")
    ax2.set_title("Exemple sur séquence FIgLib : 20200905_ValleyFire_pi-w-mobo-c")
    ax2.set_ylim(-0.03, 1.15)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_limits_and_sequence.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig1_dfire_benchmark()
    fig2_pr_and_hardneg()
    fig3_figlib_persistence()
    fig4_robustness_domain_shift()
    fig5_limits_and_sequence()
    print(f"5 figures 300 DPI générées dans {OUT_DIR}/")


if __name__ == "__main__":
    main()
