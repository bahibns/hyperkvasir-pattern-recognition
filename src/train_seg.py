"""Segmentation de polypes (HyperKvasir segmented-images) : U-Net a encodeur ConvNeXt-T, CV 5 plis groupee par clusters phash."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IN, OUT, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp")
SIZE, SEED, K = 352, 42, 5
BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"
CACHE = TMP / "seg_cache.npz"
SPLITS = OUT / "seg_splits.csv"


def find_pairs(root: Path = IN):
    imgs = sorted(p for p in root.rglob("*.jpg") if p.parent.name == "images" and "seg" in str(p).lower())
    masks = {p.name: p for p in root.rglob("*.jpg") if p.parent.name == "masks"}
    pairs = [(p, masks[p.name]) for p in imgs if p.name in masks]
    assert len(pairs) > 0 and len(pairs) == len(imgs), (len(imgs), len(masks), len(pairs))
    return pairs


def phash256(im: Image.Image) -> np.ndarray:
    from scipy.fft import dct
    g = np.asarray(im.convert("L").resize((64, 64), Image.LANCZOS), dtype=np.float32)
    d = dct(dct(g, axis=0), axis=1)[:16, :16]
    return (d > np.median(d)).ravel()


def prep(root: Path = IN, out_csv: Path = SPLITS, cache: Path = CACHE):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.model_selection import StratifiedGroupKFold
    pairs = find_pairs(root)
    X = np.zeros((len(pairs), SIZE, SIZE, 3), np.uint8)
    M = np.zeros((len(pairs), SIZE, SIZE), np.uint8)
    H = np.zeros((len(pairs), 256), np.float32)
    for i, (pi, pm) in enumerate(pairs):
        with Image.open(pi) as im:
            im = im.convert("RGB")
            H[i] = phash256(im)
            X[i] = np.asarray(im.resize((SIZE, SIZE), Image.BICUBIC))
        with Image.open(pm) as mm:
            M[i] = (np.asarray(mm.convert("L").resize((SIZE, SIZE), Image.NEAREST)) > 127).astype(np.uint8)
    dist = H.sum(1)[:, None] + H.sum(1)[None] - 2 * H @ H.T  # distance de Hamming
    n_cl, cid = connected_components(csr_matrix(dist <= 32), directed=False)
    area = M.mean((1, 2))
    strat = pd.qcut(area, 3, labels=False)
    fold = np.zeros(len(pairs), int)
    for k, (_, va) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=SEED).split(X, strat, cid)):
        fold[va] = k
    df = pd.DataFrame({"name": [p.name for p, _ in pairs], "cluster_id": cid, "fold": fold, "area": area})
    df.to_csv(out_csv, index=False)
    np.savez(cache, X=X, M=M)
    sizes = np.bincount(cid)
    print(f"{len(df)} paires | {n_cl} clusters | plus grand cluster : {sizes.max()} | images en cluster > 1 : {int((sizes[cid] > 1).sum())}")
    print("taille des plis :", np.bincount(fold).tolist(), "| aire du polype (mediane) :", round(float(np.median(area)), 3))


def make_model():
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Block(nn.Sequential):
        def __init__(self, i, o):
            super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = timm.create_model(BACKBONE, pretrained=True, features_only=True, out_indices=(0, 1, 2, 3))
            ch = self.enc.feature_info.channels()  # [96, 192, 384, 768]
            self.dec = nn.ModuleList([Block(ch[i + 1] + ch[i], ch[i]) for i in (2, 1, 0)])
            self.head = nn.Conv2d(ch[0], 1, 1)

        def forward(self, x):
            f = self.enc(x)
            y = f[3]
            for blk, skip in zip(self.dec, (f[2], f[1], f[0])):
                y = blk(torch.cat([F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1))
            return F.interpolate(self.head(y), size=x.shape[-2:], mode="bilinear", align_corners=False)

    return UNet()


def train(folds, epochs, bs, lr, wd):
    import math

    import torch
    import torch.nn.functional as F
    from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

    dev = "cuda"
    d = np.load(CACHE)
    X = torch.from_numpy(d["X"]).to(dev).permute(0, 3, 1, 2).contiguous()  # uint8 NCHW
    M = torch.from_numpy(d["M"]).to(dev)[:, None]
    df = pd.read_csv(SPLITS)
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_DEFAULT_STD, device=dev).view(1, 3, 1, 1)

    def batch(idx, augment):
        x, m = X[idx].float() / 255, M[idx].float()
        if augment:
            for dim in (3, 2):
                f = torch.rand(len(idx), device=dev) < 0.5
                x, m = torch.where(f[:, None, None, None], x.flip(dim), x), torch.where(f[:, None, None, None], m.flip(dim), m)
            r = int(torch.randint(0, 4, (1,)))
            x, m = torch.rot90(x, r, (2, 3)), torch.rot90(m, r, (2, 3))
            x = (x * (1 + 0.4 * (torch.rand(len(idx), 1, 1, 1, device=dev) - 0.5))).clamp(0, 1)
        return (x - mean) / std, m

    def loss_fn(lg, m):
        lg = lg.float()
        p = torch.sigmoid(lg)
        inter, den = (p * m).sum((1, 2, 3)), p.sum((1, 2, 3)) + m.sum((1, 2, 3))
        return F.binary_cross_entropy_with_logits(lg, m) + (1 - (2 * inter + 1) / (den + 1)).mean()

    @torch.no_grad()
    def predict(model, idx):
        model.eval()
        out = []
        for i in range(0, len(idx), 32):
            x, _ = batch(idx[i:i + 32], False)
            with torch.autocast(dev, dtype=torch.float16):
                out.append(torch.sigmoid(model(x).float()))
        return torch.cat(out)

    for k in folds:
        t0 = time.time()
        torch.manual_seed(SEED + k)
        tr = torch.from_numpy(np.where(df["fold"].to_numpy() != k)[0]).to(dev)
        va = torch.from_numpy(np.where(df["fold"].to_numpy() == k)[0]).to(dev)
        model = make_model().to(dev)
        opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": lr},
                                 {"params": list(model.dec.parameters()) + list(model.head.parameters()), "lr": lr * 10}], weight_decay=wd)
        steps_ep = math.ceil(len(tr) / bs)
        total, warm = epochs * steps_ep, steps_ep
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        scaler = torch.amp.GradScaler()
        for ep in range(epochs):
            model.train()
            perm, run = tr[torch.randperm(len(tr), device=dev)], 0.0
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                if len(idx) < 2:
                    continue  # BatchNorm exige > 1 echantillon
                x, m = batch(idx, True)
                with torch.autocast(dev, dtype=torch.float16):
                    lg = model(x)
                loss = loss_fn(lg, m)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                run += float(loss) * len(idx)
            if ep == 0 or (ep + 1) % 10 == 0 or ep == epochs - 1:
                p = predict(model, va) > 0.5
                g = M[va] > 0.5
                dice = ((2 * (p & g).sum((1, 2, 3)) + 1e-6) / (p.sum((1, 2, 3)) + g.sum((1, 2, 3)) + 1e-6)).mean()
                print(f"fold {k} ep {ep + 1}/{epochs} loss {run / len(tr):.4f} val_dice(suivi, pas de selection) {float(dice):.4f} t={time.time() - t0:.0f}s", flush=True)
        P = (predict(model, va) * 255).round().to(torch.uint8)[:, 0].cpu().numpy()
        np.savez_compressed(OUT / f"seg_oof_fold{k}.npz", idx=va.cpu().numpy(), p=P)
        print(f"fold {k} termine en {time.time() - t0:.0f}s", flush=True)
        del model, opt
        torch.cuda.empty_cache()


def metrics(out: Path = OUT, cache: Path = CACHE, splits: Path = SPLITS, figure=True):
    d = np.load(cache)
    M = d["M"].astype(bool)
    df = pd.read_csv(splits)
    P = np.zeros(M.shape, np.uint8)
    seen = np.zeros(len(df), bool)
    for k in range(K):
        f = np.load(out / f"seg_oof_fold{k}.npz")
        P[f["idx"]], seen[f["idx"]] = f["p"], True
    assert seen.all(), f"images sans prediction : {int((~seen).sum())}"
    pr = P > 127
    inter, a, b = (pr & M).sum((1, 2)), pr.sum((1, 2)), M.sum((1, 2))
    df["dice"], df["iou"] = (2 * inter + 1e-6) / (a + b + 1e-6), (inter + 1e-6) / (a + b - inter + 1e-6)
    df["size"] = pd.qcut(df["area"], 3, labels=["petit", "moyen", "grand"])
    groups = [np.flatnonzero(df["cluster_id"].to_numpy() == c) for c in df["cluster_id"].unique()]
    rng = np.random.default_rng(SEED)
    boot = lambda col: np.percentile([df[col].to_numpy()[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean()
                                      for _ in range(1000)], [2.5, 97.5])
    res = {"n": len(df), "dice_moyen": float(df["dice"].mean()), "dice_ic95": boot("dice").tolist(),
           "iou_moyen": float(df["iou"].mean()), "iou_ic95": boot("iou").tolist(),
           "dice_median": float(df["dice"].median()), "dice_poole": float(2 * inter.sum() / (a.sum() + b.sum())),
           "dice_par_pli": df.groupby("fold")["dice"].mean().round(4).to_dict(),
           "dice_par_taille": df.groupby("size", observed=True)["dice"].mean().round(4).to_dict(),
           "part_dice_sous_0.5": float((df["dice"] < 0.5).mean())}
    print(json.dumps(res, indent=1, default=float))
    json.dump(res, open(out / "seg_metrics.json", "w"), indent=1, default=float)
    df.to_csv(out / "seg_per_image.csv", index=False)
    if figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        o = np.argsort(df["dice"].to_numpy())
        pick = list(o[:4]) + list(o[len(o) // 2 - 2:len(o) // 2 + 2]) + list(o[-4:])
        fig, ax = plt.subplots(3, 4, figsize=(12, 9))
        for a_, i in zip(ax.ravel(), pick):
            a_.imshow(d["X"][i])
            a_.contour(M[i], [0.5], colors="lime", linewidths=1)
            a_.contour(pr[i], [0.5], colors="red", linewidths=1)
            a_.set_title(f"Dice {df['dice'][i]:.2f} | aire {df['area'][i]:.2f}", fontsize=9)
            a_.axis("off")
        plt.suptitle("vert = verite, rouge = prediction ; lignes : 4 pires, 4 medianes, 4 meilleures (CV)")
        plt.tight_layout()
        plt.savefig(out / "seg_overlays.png", dpi=80)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--metrics", action="store_true")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    a = ap.parse_args()
    if a.prep:
        prep()
    if a.train:
        train([int(f) for f in a.folds.split(",")], a.epochs, a.bs, a.lr, a.wd)
    if a.metrics:
        metrics()
