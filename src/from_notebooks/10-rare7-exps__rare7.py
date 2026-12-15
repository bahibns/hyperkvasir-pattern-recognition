import argparse
import json
import math
import os
import random
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from torchvision.transforms import v2

IN, OUT, N16, IMG = Path("/kaggle/input"), Path("/kaggle/working"), 10479, 224
BB = "convnext_tiny.fb_in22k_ft_in1k"

ap = argparse.ArgumentParser()
ap.add_argument("--exps", nargs="+", default=[])
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--views", type=int, default=10)    # vues augmentees par image (R2, R3)
ap.add_argument("--epochs", type=int, default=30)   # R4, R5
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--ls", type=float, default=0.1)
ap.add_argument("--mix", type=float, default=0.5)
ap.add_argument("--tag", default="")                # SMOKE pour le test rapide
ap.add_argument("--cache_only", action="store_true")
args = ap.parse_args()

CFG = {"R1": dict(kind="probe", views=0, color=False),
       "R2": dict(kind="probe", views=args.views, color=False),
       "R3": dict(kind="probe", views=args.views, color=True),
       "R4": dict(kind="ft", init="exp006"),
       "R5": dict(kind="ft", init="in22k")}

GEO = v2.Compose([v2.RandomResizedCrop(IMG, scale=(0.5, 1.0), ratio=(0.8, 1.25), antialias=True),
                  v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(15)])
COL = v2.Compose([v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
                  v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3)])


def log(msg: str) -> None:
    print(msg, flush=True)


def find_file(name: str, pred=lambda p: True) -> Path:
    hits = [p for p in IN.rglob(name) if p.parent.name != "hk16_oof" and pred(p)]
    if len(hits) != 1:
        raise FileNotFoundError(f"{name} : 1 emplacement attendu, {len(hits)} trouves {hits}")
    return hits[0]


def load_resize(fp: str) -> np.ndarray:
    with Image.open(fp) as im:
        return np.asarray(im.convert("RGB").resize((IMG, IMG), Image.BICUBIC), dtype=np.uint8)


def get_images(full: pd.DataFrame) -> np.ndarray:
    cache = Path("/tmp/cache7_224.npy")
    if cache.exists():
        return np.load(cache)
    t0 = time.time()
    with ThreadPool(os.cpu_count()) as pool:
        X = np.stack(pool.map(load_resize, full["filepath"].tolist(), chunksize=64))
    tmp = Path(f"/tmp/cache7_224.{os.getpid()}.npy")  # ecriture atomique
    np.save(tmp, X)
    os.replace(tmp, cache)
    log(f"cache7 224px construit en {time.time() - t0:.0f}s")
    return X


def augment(x: torch.Tensor, color: bool) -> torch.Tensor:  # x : uint8 CHW sur GPU
    x = torch.rot90(x, random.randint(0, 3), (1, 2))
    x = GEO(x)
    return COL(x) if color else x


@torch.no_grad()
def embed_nchw(m, xb_u8, mean, std, tta: bool):
    x = (xb_u8.float() - mean) / std
    with torch.autocast("cuda", dtype=torch.float16):
        f = m(x).float()
        if tta:
            f = (f + m(x.flip(3)).float()) / 2
    return Fnn.normalize(f, dim=1).cpu()


def proba7(clf, E):
    P = np.zeros((len(E), 7), np.float32)
    P[:, clf.classes_] = clf.predict_proba(E)
    return P


@torch.no_grad()
def predict_ft(model, Xt, idx, dev, mean, std):
    model.eval()
    out = []
    for i in range(0, len(idx), 128):
        x = Xt[torch.from_numpy(idx[i:i + 128])].to(dev).permute(0, 3, 1, 2).float()
        x = (x - mean) / std
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.softmax(model(x).float(), 1) + torch.softmax(model(x.flip(3)).float(), 1)
        out.append((p / 2).cpu())
    return torch.cat(out).numpy()


def fold_f1(P, rows, y7):
    r = rows[rows >= N16]
    return float(f1_score(y7[r], P[r].argmax(1), labels=list(range(7)), average="macro", zero_division=0))


def run_probe(exp, seed, C):
    cfg, fold, is_test, te, rare, y7 = CFG[exp], C["fold"], C["is_test"], C["te"], C["rare"], C["y7"]
    V, base = cfg["views"], C["base"]
    aug = None
    if V:
        random.seed(seed)
        torch.manual_seed(seed)
        chunks, buf = [], []
        for _ in range(V):
            for i in range(len(rare)):
                buf.append(augment(C["Xrare_g"][i], cfg["color"]))
                if len(buf) == 128:
                    chunks.append(embed_nchw(C["m"], torch.stack(buf), C["mean"], C["std"], False))
                    buf = []
        if buf:
            chunks.append(embed_nchw(C["m"], torch.stack(buf), C["mean"], C["std"], False))
        aug = torch.cat(chunks).numpy().reshape(V, len(rare), -1)
    P = np.full((len(is_test), 7), np.nan, np.float32)
    Pte = np.zeros((len(te), 7), np.float32)
    for k in args.folds:
        trn = rare[fold[rare] != k]
        Etr, ytr = base[trn], y7[trn]
        if V:
            Etr = np.concatenate([Etr, aug[:, trn - N16].reshape(-1, aug.shape[-1])])
            ytr = np.concatenate([ytr, np.tile(y7[trn], V)])
        clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(Etr, ytr)
        rows = np.where((~is_test) & (fold == k))[0]
        P[rows] = proba7(clf, base[rows])
        Pte += proba7(clf, base[te]) / len(args.folds)
        log(f"{exp} s{seed} pli {k}: train {len(Etr)} lignes | rares val {int((rows >= N16).sum())} | "
            f"macro-F1(7) {fold_f1(P, rows, y7):.3f}")
    P[te] = Pte
    return P


def build_ft(exp, k, C):
    if CFG[exp]["init"] == "exp006":
        model = timm.create_model(BB, pretrained=False, num_classes=7)
        sd = torch.load(C["W6"][k], map_location="cpu")
        sd = {a: b for a, b in sd.items() if not a.startswith("head.fc.")}  # nouvelle tete a 7 sorties
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) == {"head.fc.weight", "head.fc.bias"}, (missing, unexpected)
    else:
        model = timm.create_model(BB, pretrained=True, num_classes=7)
    return model.to(C["dev"])


def run_ft(exp, seed, C):
    dev, mean, std = C["dev"], C["mean"], C["std"]
    fold, is_test, te, rare, y7 = C["fold"], C["is_test"], C["te"], C["rare"], C["y7"]
    P = np.full((len(is_test), 7), np.nan, np.float32)
    Pte = np.zeros((len(te), 7), np.float32)
    for k in args.folds:
        s = seed * 100 + k
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        t0 = time.time()
        model = build_ft(exp, k, C)
        tr = rare[fold[rare] != k]
        ytr = y7[tr]
        cnt = np.bincount(ytr, minlength=7)
        assert cnt.min() > 0
        p_s = (1.0 / cnt)[ytr].astype(np.float64)
        p_s /= p_s.sum()
        crit = nn.CrossEntropyLoss(label_smoothing=args.ls)  # l'echantillonnage equilibre les classes
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        spe = max(1, len(tr) // args.batch)
        total, warm = args.epochs * spe, spe
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda st: (st + 1) / warm if st < warm
            else 0.5 * (1 + math.cos(math.pi * (st - warm) / max(1, total - warm))))
        scaler = torch.amp.GradScaler("cuda")
        g = np.random.default_rng(s)
        for ep in range(args.epochs):
            model.train()
            for _ in range(spe):
                b = g.choice(len(tr), size=args.batch, replace=True, p=p_s)
                xb = torch.stack([augment(C["Xrare_g"][tr[j] - N16], False) for j in b])
                x = (xb.float() - mean) / std
                yb = torch.from_numpy(ytr[b]).to(dev)
                lam, yb2 = 1.0, yb
                if args.mix > 0 and random.random() < args.mix:
                    pm = torch.randperm(x.size(0), device=dev)
                    yb2, src = yb[pm], x[pm]
                    if random.random() < 0.5:  # Mixup
                        lam = float(np.random.beta(0.4, 0.4))
                        x = lam * x + (1 - lam) * src
                    else:  # CutMix
                        Hh, Ww = x.shape[2], x.shape[3]
                        r = math.sqrt(1 - float(np.random.beta(1.0, 1.0)))
                        ch, cw = int(Hh * r), int(Ww * r)
                        cy, cx = random.randint(0, Hh), random.randint(0, Ww)
                        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, Hh)
                        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, Ww)
                        x = x.clone()
                        x[:, :, y1:y2, x1:x2] = src[:, :, y1:y2, x1:x2]
                        lam = 1 - (y2 - y1) * (x2 - x1) / (Hh * Ww)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(x)
                    loss = crit(out, yb) if lam == 1.0 else lam * crit(out, yb) + (1 - lam) * crit(out, yb2)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
        t_train = time.time() - t0
        rows = np.where((~is_test) & (fold == k))[0]
        P[rows] = predict_ft(model, C["Xt"], rows, dev, mean, std)
        Pte += predict_ft(model, C["Xt"], te, dev, mean, std) / len(args.folds)
        log(f"{exp} s{seed} pli {k}: train {len(tr)} | {args.epochs} ep en {t_train:.0f}s | "
            f"total {time.time() - t0:.0f}s | rares val {int((rows >= N16).sum())} | "
            f"macro-F1(7) {fold_f1(P, rows, y7):.3f} | mem max {torch.cuda.max_memory_allocated() / 1e9:.1f} Go")
        del model, opt
        torch.cuda.empty_cache()
    P[te] = Pte
    return P


def main() -> None:
    dev = "cuda:0"
    torch.backends.cudnn.benchmark = True
    full = pd.read_csv(find_file("splits23.csv"))
    classes = json.load(open(find_file("classes23.json")))
    assert len(full) == N16 + 183 and len(classes) == 23
    rare = np.arange(N16, len(full))
    y7 = np.full(len(full), -1)
    y7[rare] = full.loc[rare, "label"].map({c: i for i, c in enumerate(classes[16:])}).to_numpy()
    assert (y7[rare] >= 0).all()
    X = get_images(full)
    assert X.shape == (len(full), IMG, IMG, 3) and X.dtype == np.uint8
    if args.cache_only:
        log("cache pret")
        return
    if not args.exps:
        raise SystemExit("--exps requis")
    Xt = torch.from_numpy(X)
    fold = full["fold"].to_numpy()
    is_test = full["is_test"].to_numpy().astype(bool)
    te = np.where(is_test)[0]
    cfg0 = timm.data.resolve_data_config({}, model=timm.create_model(BB, pretrained=False, num_classes=7))
    f = lambda v: torch.tensor(v, device=dev).view(1, 3, 1, 1) * 255
    C = dict(dev=dev, Xt=Xt, fold=fold, is_test=is_test, te=te, rare=rare, y7=y7,
             mean=f(cfg0["mean"]), std=f(cfg0["std"]),
             Xrare_g=Xt[torch.from_numpy(rare)].permute(0, 3, 1, 2).contiguous().to(dev))
    log(f"modele {BB} | mean/std {cfg0['mean']} {cfg0['std']} | rares {len(rare)} | test {len(te)}")
    if any(CFG[e]["kind"] == "probe" for e in args.exps):
        m = timm.create_model(BB, pretrained=True, num_classes=0).to(dev).eval()
        t0 = time.time()
        base = [embed_nchw(m, Xt[i:i + 128].to(dev).permute(0, 3, 1, 2), C["mean"], C["std"], True)
                for i in range(0, len(Xt), 128)]
        C["m"], C["base"] = m, torch.cat(base).numpy()
        log(f"embeddings de base {C['base'].shape} en {time.time() - t0:.0f}s")
    if any(CFG[e].get("init") == "exp006" for e in args.exps):
        C["W6"] = {k: find_file(f"model_EXP-006_fold{k}.pt") for k in range(5)}
    pre = f"{args.tag}_" if args.tag else ""
    for exp in args.exps:
        for seed in (args.seeds[:1] if exp == "R1" else args.seeds):
            t0 = time.time()
            P = run_probe(exp, seed, C) if CFG[exp]["kind"] == "probe" else run_ft(exp, seed, C)
            np.save(OUT / f"p7_{pre}{exp}_s{seed}.npy", P)
            ok = ~np.isnan(P[rare]).any(1)
            fo = float(f1_score(y7[rare][ok], P[rare][ok].argmax(1), labels=list(range(7)),
                                average="macro", zero_division=0))
            log(f"== {exp} seed {seed} termine en {time.time() - t0:.0f}s | OOF rares ({int(ok.sum())}/183) "
                f"macro-F1(7) {fo:.4f}")
    log("fini")


if __name__ == "__main__":
    main()