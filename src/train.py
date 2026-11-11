"""Entraînement d'un modèle + évaluation finale.

Exemples (depuis la racine du dépôt) :
    # modèle pré-entraîné : lr plus faible pour le backbone, gelé pendant 1 époque
    python -m src.train --root ... --model resnet50 --lr 1e-3 --lr-backbone 1e-4 --freeze-epochs 1
    python -m src.train --root data/processed/dfire_320 --model simple_cnn --sample 64 --epochs 2   # test CPU
    python -m src.train --root /kaggle/input/datasets/<user>/dfire-320 --model simple_cnn --out /kaggle/working/results

Déroulement : entraînement, choix du meilleur modèle sur la VALIDATION (average precision),
choix du seuil sur la validation, puis UNE seule évaluation sur le test.
Sorties dans <out>/<model>_seed<seed>/ : history.csv, best.pt, metrics.json, test_predictions.csv,
confusion_matrix.png, pr_curve.png
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import make_loaders, pos_weight
from src.evaluate import (best_f1_threshold, compute_metrics, plot_confusion, plot_pr_curve, predict)
from src.models import build_model, count_params, get_head, split_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(a):
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(a.out, f"{a.model}_seed{a.seed}")
    os.makedirs(out, exist_ok=True)
    print(f"Appareil : {device} | modèle : {a.model} | sortie : {out}")

    loaders = make_loaders(a.root, a.batch_size, a.img_size, a.num_workers, a.sample, a.seed)
    model = build_model(a.model, pretrained=not a.no_pretrained).to(device)
    print(f"Paramètres : {count_params(model) / 1e6:.2f} M")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight(a.root).to(device))
    backbone, head = split_params(model)
    lr_backbone = a.lr_backbone if a.lr_backbone is not None else a.lr
    opt = torch.optim.AdamW([{"params": backbone, "lr": lr_backbone}, {"params": head, "lr": a.lr}],
                            weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best_ap, bad, best_path = [], -1.0, 0, os.path.join(out, "best.pt")
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        frozen = epoch <= a.freeze_epochs  # backbone gelé pendant les premières époques
        for p_ in backbone:
            p_.requires_grad = not frozen
        model.train()
        if frozen:  # backbone en mode éval (BatchNorm figée), seule la tête s'entraîne
            model.eval()
            get_head(model).train()
        tot, n = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()

        p, y = predict(model, loaders["val"], device)
        m = compute_metrics(y, p)
        val_loss = F.binary_cross_entropy(torch.tensor(p).clamp(1e-6, 1 - 1e-6), torch.tensor(y)).item()
        row = {"epoch": epoch, "train_loss": tot / n, "val_loss": val_loss, "val_f1": m["f1"],
               "val_precision": m["precision"], "val_recall": m["recall"],
               "val_ap": m["average_precision"], "seconds": time.time() - t0}
        history.append(row)
        print(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))

        if m["average_precision"] > best_ap:
            best_ap, bad = m["average_precision"], 0
            torch.save(model.state_dict(), best_path)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"Arrêt anticipé (pas d'amélioration depuis {a.patience} époques)")
                break
    pd.DataFrame(history).to_csv(os.path.join(out, "history.csv"), index=False)

    # --- Évaluation finale : meilleur modèle, seuil choisi sur la validation, test une seule fois ---
    model.load_state_dict(torch.load(best_path, map_location=device))
    pv, yv = predict(model, loaders["val"], device)
    thr = best_f1_threshold(yv, pv)
    pt, yt = predict(model, loaders["test"], device)
    res = {"model": a.model, "seed": a.seed, "params": count_params(model), "best_val_ap": best_ap,
           "args": vars(a), "test_at_0.5": compute_metrics(yt, pt, 0.5), "test_at_val_threshold": compute_metrics(yt, pt, thr)}
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)

    d = loaders["test"].dataset.df
    pd.DataFrame({"image_path": d["image_path"].values, "source": d["source"].values,
                  "label": yt.astype(int), "prob_smoke": pt}).to_csv(os.path.join(out, "test_predictions.csv"), index=False)
    plot_confusion(res["test_at_val_threshold"], os.path.join(out, "confusion_matrix.png"), f"{a.model} (seuil {thr:.2f})")
    plot_pr_curve(yt, pt, os.path.join(out, "pr_curve.png"), a.model)

    for k in ("test_at_0.5", "test_at_val_threshold"):
        m = res[k]
        print(f"[{k}] seuil {m['threshold']:.2f} | P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} "
              f"AP {m['average_precision']:.3f} | TN {m['tn']} FP {m['fp']} FN {m['fn']} TP {m['tp']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dossier contenant metadata.csv et images/")
    ap.add_argument("--model", default="simple_cnn",
                    choices=["simple_cnn", "mobilenet_v3", "resnet50", "efficientnet_b0", "efficientnet_b3"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-backbone", type=float, default=None,
                    help="learning rate du backbone (défaut : égal à --lr). Ex. 1e-4 pour un modèle pré-entraîné")
    ap.add_argument("--freeze-epochs", type=int, default=0, help="nb d'époques initiales avec backbone gelé")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample", type=int, default=None, help="nb d'images par split (test rapide)")
    ap.add_argument("--no-pretrained", action="store_true", help="n'utilise pas les poids ImageNet")
    main(ap.parse_args())
