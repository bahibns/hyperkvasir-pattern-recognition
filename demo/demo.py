"""Demo HyperKvasir : recalcule les scores publies depuis les predictions du depot (sans GPU, sans images).

Usage (depuis la racine du depot) : python demo/demo.py [EXP-006]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OOF, PROTO = ROOT / "results" / "oof", ROOT / "protocol"
EXP = sys.argv[1] if len(sys.argv) > 1 else "EXP-006"
T = {"EXP-006": 0.667}.get(EXP, 1.0)  # temperature ajustee sur la CV (rapport, 7.1)


def macro_f1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp, r, c = np.diag(cm).astype(float), cm.sum(1), cm.sum(0)
    with np.errstate(all="ignore"):
        return np.nanmean(2 * tp / (r + c)), cm


def temper(p, t):
    q = np.clip(p, 1e-12, 1) ** (1 / t)
    return q / q.sum(1, keepdims=True)


sp = pd.read_csv(PROTO / "splits.csv")
classes = json.load(open(OOF / "classes.json"))
ci = {c: i for i, c in enumerate(classes)}
y = sp.label.map(ci).to_numpy()
is_t = sp.is_test.astype(bool).to_numpy()
reg = pd.read_csv(OOF / "registry.csv").set_index("exp_id")
k = len(classes)

oof = np.load(OOF / f"oof_{EXP}.npy")[~is_t]
tst = np.load(OOF / f"test_probs_{EXP}.npy")
assert oof.shape == (int((~is_t).sum()), k) and tst.shape == (int(is_t.sum()), k), "formes inattendues"

f1_cv, cm_cv = macro_f1(y[~is_t], oof.argmax(1), k)
f1_te, cm_te = macro_f1(y[is_t], tst.argmax(1), k)
print(f"{EXP} | {len(sp)} images, {k} classes, {int(is_t.sum())} test")
print(f"macro-F1 CV   recalculee {f1_cv:.4f} | publiee {reg.macro_f1_cv[EXP]:.4f}")
print(f"macro-F1 test recalculee {f1_te:.4f} | publiee {reg.macro_f1_test[EXP]:.4f}")

short = [c.replace("ulcerative-colitis-grade-", "UC-") for c in classes]
rec = np.diag(cm_cv) / cm_cv.sum(1)
worst = np.argsort(rec)[:3]
print("classes les plus difficiles (rappel CV) :", ", ".join(f"{short[i]} {rec[i]:.2f}" for i in worst))

rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
ti = np.flatnonzero(is_t)
pc = temper(tst, T)
print(f"\n5 images de test tirees au hasard (T = {T}) :")
for j in rng.choice(len(ti), 5, replace=False):
    top = pc[j].argsort()[::-1][:3]
    ok = "OK " if top[0] == y[ti[j]] else "ERR"
    print(f"[{ok}] {Path(sp.filepath[ti[j]]).name[:18]:18} vrai={short[y[ti[j]]]:<18} "
          + " | ".join(f"{short[c]} {pc[j, c]:.2f}" for c in top) + f"  (brut {tst[j].max():.2f})")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rn = cm_te / np.clip(cm_te.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(k), short, rotation=90, fontsize=7)
    ax.set_yticks(range(k), short, fontsize=7)
    ax.set_title(f"{EXP} : matrice de confusion (test, normalisee par ligne)")
    plt.tight_layout()
    out = ROOT / "demo" / f"confusion_test_{EXP}.png"
    plt.savefig(out, dpi=130)
    print("\nfigure :", out)
except ImportError:
    print("matplotlib absent : figure ignoree")