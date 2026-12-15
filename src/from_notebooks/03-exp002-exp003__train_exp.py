import argparse
import hashlib
import json
import math
import os
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

MD5 = "2b1237a61b826fef5cd696366b743cbd"
OUT = Path("/kaggle/working")

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--img", type=int, default=224)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()


def find_splits() -> Path:
    for p in Path("/kaggle/input").rglob("splits.csv"):
        if hashlib.md5(p.read_bytes()).hexdigest() == MD5:
            return p
    raise FileNotFoundError("splits.csv (md5 attendu) introuvable sous /kaggle/input")


def load_resize(task: tuple) -> np.ndarray:
    fp, size = task
    with Image.open(fp) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.uint8)


def log(msg: str) -> None:
    print(f"[{args.exp}] {msg}", flush=True)


def main() -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda:0"  # une seule carte visible par processus (CUDA_VISIBLE_DEVICES)

    df = pd.read_csv(find_splits())
    classes = sorted(df["label"].unique())
    K = len(classes)
    assert K == 16 and len(df) == 10479, (K, len(df))
    json.dump(classes, open(OUT / "classes.json", "w"))
    y = df["label"].map({c: i for i, c in enumerate(classes)}).to_numpy()

    cache = Path(f"/tmp/cache_{args.img}.npy")
    if cache.exists():
        X = np.load(cache)
    else:
        t0 = time.time()
        with Pool(os.cpu_count()) as p:
            X = np.stack(p.map(load_resize, [(f, args.img) for f in df["filepath"]], chunksize=64))
        np.save(cache, X)
        log(f"cache {args.img}px construit en {time.time() - t0:.0f}s")
    assert X.shape == (len(df), args.img, args.img, 3) and X.dtype == np.uint8
    X_t, y_t = torch.from_numpy(X), torch.from_numpy(y)

    probe = timm.create_model(args.model, pretrained=True, num_classes=K)
    cfg = timm.data.resolve_data_config({}, model=probe)
    log(f"modele {args.model} | timm mean/std {cfg['mean']} {cfg['std']} | img {args.img}")
    mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1) * 255
    del probe

    def prep(xb: torch.Tensor, train: bool) -> torch.Tensor:
        x = xb.to(dev, non_blocking=True).permute(0, 3, 1, 2).float()
        if train:
            n = x.size(0)
            x = torch.where((torch.rand(n, device=dev) < 0.5).view(-1, 1, 1, 1), x.flip(3), x)
            x = torch.where((torch.rand(n, device=dev) < 0.5).view(-1, 1, 1, 1), x.flip(2), x)
        return (x - mean) / std

    @torch.no_grad()
    def predict(model: nn.Module, idx: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        for i in range(0, len(idx), 128):
            xb = prep(X_t[torch.from_numpy(idx[i:i + 128])], False)
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(torch.softmax(model(xb).float(), 1).cpu())
        return torch.cat(out).numpy()

    def run_fold(k: int) -> None:
        done = OUT / f"oof_{args.exp}_fold{k}.npz"
        if done.exists():
            log(f"pli {k} deja termine, saute")
            return
        tr = np.where((~df["is_test"]) & (df["fold"] != k))[0]
        va = np.where((~df["is_test"]) & (df["fold"] == k))[0]
        te = np.where(df["is_test"])[0]
        assert set(df.loc[tr, "cluster_id"]).isdisjoint(df.loc[va, "cluster_id"]), "fuite de cluster"
        log(f"pli {k}: train {len(tr)} | val {len(va)} | test {len(te)}")

        cnt = np.bincount(y[tr], minlength=K)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(len(tr) / (K * cnt), dtype=torch.float32, device=dev))
        model = timm.create_model(args.model, pretrained=True, num_classes=K).to(dev)
        opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        spe = len(tr) // args.batch
        total, warm = args.epochs * spe, spe
        sched = LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                         else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        scaler = torch.amp.GradScaler("cuda")

        ck = OUT / f"ckpt_{args.exp}_fold{k}.pt"
        start = 0
        if ck.exists():
            s = torch.load(ck, map_location=dev, weights_only=False)
            model.load_state_dict(s["model"])
            opt.load_state_dict(s["opt"])
            sched.load_state_dict(s["sched"])
            scaler.load_state_dict(s["scaler"])
            start = s["epoch"] + 1
            log(f"reprise a l'epoque {start}")

        g = torch.Generator().manual_seed(args.seed + k + start)
        for ep in range(start, args.epochs):
            model.train()
            t0, run = time.time(), 0.0
            perm = torch.from_numpy(tr)[torch.randperm(len(tr), generator=g)]
            for i in range(spe):
                b = perm[i * args.batch:(i + 1) * args.batch]
                xb, yb = prep(X_t[b], True), y_t[b].to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = crit(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                run += loss.item()
            f1 = f1_score(y[va], predict(model, va).argmax(1), average="macro")
            log(f"pli {k} ep {ep + 1}/{args.epochs} | loss {run / spe:.4f} | val macro-F1 {f1:.4f} | "
                f"{time.time() - t0:.0f}s | mem max {torch.cuda.max_memory_allocated() / 1e9:.1f} Go")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep}, ck)

        np.savez(done, idx=va, probs=predict(model, va))
        np.save(OUT / f"test_{args.exp}_fold{k}.npy", predict(model, te))
        torch.save(model.state_dict(), OUT / f"model_{args.exp}_fold{k}.pt")
        ck.unlink()
        del model, opt
        torch.cuda.empty_cache()

    for k in args.folds:
        run_fold(k)
    log("fini")


if __name__ == "__main__":
    main()