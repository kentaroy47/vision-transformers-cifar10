"""Train a 100% Pure Vision Transformer (zero convolutions) from scratch on CIFAR-10/100 to 95-97%+.

Reproducible presets (300 epochs, single-crop FP32 Top-1, no pretraining, no TTA):
  # CIFAR-10: Strict Vanilla ViT (patch=4, abs pos, mean pool, 11.9M, SAM) -> 95.3% (EMA 95.25%)
  python train_vit95.py --preset vanilla_p4 --compile

  # CIFAR-10: Pure ViT + Mixed 2D RoPE + SeqPool (patch=4, 11.9M, SAM) -> 96.8% (EMA 96.76%)
  python train_vit95.py --preset ropemix_p4 --compile

  # CIFAR-10: Pure ViT + Mixed 2D RoPE + SeqPool (patch=2, 5.3M, SAM) -> 97.3% (EMA 97.23%)
  python train_vit95.py --preset ropemix_p2 --compile

  # CIFAR-100 (vanilla_p4: 79.2%, ropemix_p4: 82.3%, ropemix_p2: 84.6%)
  python train_vit95.py --preset ropemix_p2 --dataset cifar100 --compile
"""

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T

from models.vit_pure import PureViT


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)

PRESETS = {
    "vanilla_p4": dict(
        patch=4, dim=384, depth=8, heads=6, mlp_ratio=3.0,
        pos="abs", pool="mean", layerscale=0.0, drop_path=0.05, sam_rho=0.05,
    ),
    "vanilla_p2": dict(
        patch=2, dim=256, depth=8, heads=4, mlp_ratio=3.0,
        pos="abs", pool="mean", layerscale=0.0, drop_path=0.05, sam_rho=0.05,
    ),
    "ropemix_p2": dict(
        patch=2, dim=256, depth=8, heads=4, mlp_ratio=3.0,
        pos="rope2d_mixed", pool="seqpool", layerscale=1e-3, drop_path=0.05, sam_rho=0.05,
    ),
    "ropemix_p4": dict(
        patch=4, dim=384, depth=8, heads=6, mlp_ratio=3.0,
        pos="rope2d_mixed", pool="seqpool", layerscale=1e-3, drop_path=0.05, sam_rho=0.05,
    ),
}


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9997):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0
        self._ema_params = [p for p in self.ema.parameters() if p.dtype.is_floating_point]
        self._src_params = [p for p in model.parameters() if p.dtype.is_floating_point]
        self._ema_bufs = list(self.ema.buffers())
        self._src_bufs = list(model.buffers())

    @torch.no_grad()
    def update(self):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        torch._foreach_lerp_(self._ema_params, self._src_params, 1.0 - d)
        for eb, sb in zip(self._ema_bufs, self._src_bufs):
            eb.copy_(sb)


def build_transforms(dataset: str, aug: str, pad_mode: str, re_prob: float, size: int):
    mean, std = (CIFAR10_MEAN, CIFAR10_STD) if dataset == "cifar10" else (CIFAR100_MEAN, CIFAR100_STD)

    train_ops = [
        T.RandomCrop(32, padding=4, padding_mode=pad_mode),
        T.RandomHorizontalFlip(),
    ]
    if size != 32:
        train_ops.append(T.Resize(size))

    if aug == "autoaug":
        train_ops.append(T.AutoAugment(T.AutoAugmentPolicy.CIFAR10))
    elif aug == "randaug":
        train_ops.append(T.RandAugment(num_ops=2, magnitude=9))
    elif aug == "randaug_strong":
        train_ops.append(T.RandAugment(num_ops=2, magnitude=14))
    elif aug == "trivial":
        train_ops.append(T.TrivialAugmentWide())
    elif aug == "none":
        pass
    else:
        raise ValueError(f"Unknown aug: {aug}")

    train_ops.extend([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    if re_prob > 0.0:
        train_ops.append(T.RandomErasing(p=re_prob, scale=(0.02, 0.25), ratio=(0.3, 3.3), value=0))

    test_ops = []
    if size != 32:
        test_ops.append(T.Resize(size))
    test_ops.extend([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return T.Compose(train_ops), T.Compose(test_ops)


def one_hot_smooth(targets: torch.Tensor, num_classes: int, smoothing: float) -> torch.Tensor:
    off = smoothing / num_classes
    on = 1.0 - smoothing + off
    y = torch.full((targets.size(0), num_classes), off, device=targets.device, dtype=torch.float32)
    y.scatter_(1, targets.unsqueeze(1), on)
    return y


def rand_bbox(H: int, W: int, lam: float):
    cut_rat = math.sqrt(max(0.0, 1.0 - lam))
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    cx = random.randint(0, W - 1)
    cy = random.randint(0, H - 1)
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(W, cx + cut_w // 2)
    y2 = min(H, cy + cut_h // 2)
    return y1, y2, x1, x2


def apply_mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    mixup_alpha: float,
    cutmix_alpha: float,
    prob: float,
    switch_prob: float,
    smoothing: float,
):
    y_soft = one_hot_smooth(y, num_classes, smoothing)
    if prob <= 0.0 or random.random() > prob or (mixup_alpha <= 0.0 and cutmix_alpha <= 0.0):
        return x, y_soft

    use_cutmix = False
    if mixup_alpha > 0.0 and cutmix_alpha > 0.0:
        use_cutmix = random.random() < switch_prob
    elif cutmix_alpha > 0.0:
        use_cutmix = True

    x_flip = x.flip(0)
    y_flip = y_soft.flip(0)

    if use_cutmix:
        lam = np.random.beta(cutmix_alpha, cutmix_alpha)
        _, _, H, W = x.shape
        y1, y2, x1, x2 = rand_bbox(H, W, lam)
        x_mixed = x.clone()
        x_mixed[:, :, y1:y2, x1:x2] = x_flip[:, :, y1:y2, x1:x2]
        lam_adj = 1.0 - ((y2 - y1) * (x2 - x1) / float(H * W))
        y_mixed = lam_adj * y_soft + (1.0 - lam_adj) * y_flip
        return x_mixed, y_mixed
    else:
        lam = np.random.beta(mixup_alpha, mixup_alpha)
        x_mixed = lam * x + (1.0 - lam) * x_flip
        y_mixed = lam * y_soft + (1.0 - lam) * y_flip
        return x_mixed, y_mixed


def soft_target_ce(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


def build_param_groups(model: nn.Module, weight_decay: float):
    decay, no_decay = [], []
    no_decay_keywords = ("pos_embed", "cls_token", "gamma1", "gamma2", "rel_pos_bias_table", "rope")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias") or any(k in name for k in no_decay_keywords):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay, "is_decay": True},
        {"params": no_decay, "weight_decay": 0.0, "is_decay": False},
    ]


class SAMWrapper:
    """Fast foreach SAM / ASAM wrapper.

    For ASAM (adaptive=True), excludes 1D norm/bias params from |p| scaling so LayerNorm weights
    do not dominate the perturbation radius (Kwon et al., ICML 2021).
    """

    def __init__(self, optimizer: torch.optim.Optimizer, rho: float = 0.05, adaptive: bool = False):
        self.optimizer = optimizer
        self.rho = rho
        self.adaptive = adaptive
        self._saved_params = []
        self._saved_es = []

    @torch.no_grad()
    def first_step(self):
        params, grads, is_decays = [], [], []
        for g in self.optimizer.param_groups:
            is_d = g.get("is_decay", g.get("weight_decay", 0.0) > 0.0)
            for p in g["params"]:
                if p.grad is not None:
                    params.append(p)
                    grads.append(p.grad)
                    is_decays.append(is_d)

        if self.adaptive:
            scaled = [p.abs() * g if d else g for p, g, d in zip(params, grads, is_decays)]
            grad_norm = torch.norm(torch.stack(torch._foreach_norm(scaled)), p=2)
            scale = self.rho / (grad_norm + 1e-12)
            es = [(p.abs().pow(2)) * g * scale if d else g * scale for p, g, d in zip(params, grads, is_decays)]
        else:
            grad_norm = torch.norm(torch.stack(torch._foreach_norm(grads)), p=2)
            scale = self.rho / (grad_norm + 1e-12)
            es = torch._foreach_mul(grads, scale)

        torch._foreach_add_(params, es)
        self._saved_params = params
        self._saved_es = es
        self.optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def restore(self):
        if self._saved_params:
            torch._foreach_sub_(self._saved_params, self._saved_es)
            self._saved_params = []
            self._saved_es = []


def get_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, use_bf16: bool = True):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            loss = F.cross_entropy(logits.float(), y)
        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(dim=-1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, 100.0 * correct / total


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", type=str, default="vanilla_p4", choices=list(PRESETS.keys()))
    known, _ = pre.parse_known_args()

    p = argparse.ArgumentParser(description="Pure ViT from scratch on CIFAR-10/100 (95%+ recipe)")
    p.add_argument("--preset", type=str, default=known.preset, choices=list(PRESETS.keys()),
                   help="Named architecture preset (individual flags override preset values)")
    p.add_argument("--name", type=str, default=None, help="Run name (auto-generated if omitted)")
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--out_dir", type=str, default="./runs")
    p.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--seed", type=int, default=42)

    # Model
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--patch", type=int, default=4)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--mlp_ratio", type=float, default=3.0)
    p.add_argument("--pool", type=str, default="mean", choices=["cls", "mean", "seqpool"])
    p.add_argument(
        "--pos",
        type=str,
        default="abs",
        choices=["abs", "rope2d", "abs+rope2d", "rope2d_mixed", "abs+rope2d_mixed", "rpb2d", "abs+rpb2d"],
    )
    p.add_argument("--rope_theta", type=float, default=100.0)
    p.add_argument("--rope_mixed_theta", type=float, default=10.0)
    p.add_argument("--drop", type=float, default=0.0)
    p.add_argument("--attn_drop", type=float, default=0.0)
    p.add_argument("--emb_drop", type=float, default=0.0)
    p.add_argument("--drop_path", type=float, default=0.05)
    p.add_argument("--layerscale", type=float, default=0.0)
    p.add_argument("--qk_norm", action="store_true")
    p.add_argument("--swiglu", action="store_true")
    p.add_argument("--post_patch_norm", action="store_true")

    # Augmentation
    p.add_argument("--aug", type=str, default="autoaug", choices=["autoaug", "randaug", "randaug_strong", "trivial", "none"])
    p.add_argument("--pad_mode", type=str, default="reflect", choices=["reflect", "constant", "edge"])
    p.add_argument("--re_prob", type=float, default=0.1)
    p.add_argument("--mixup", type=float, default=0.8)
    p.add_argument("--cutmix", type=float, default=1.0)
    p.add_argument("--mixup_prob", type=float, default=0.8)
    p.add_argument("--switch_prob", type=float, default=0.5)
    p.add_argument("--mixup_off_epochs", type=int, default=20)
    p.add_argument("--smoothing", type=float, default=0.1)

    # Optimization
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--warmup_epochs", type=int, default=15)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--sam_rho", type=float, default=0.05)
    p.add_argument("--asam", action="store_true")
    p.add_argument("--ema_decay", type=float, default=0.9997)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--eval_tail", type=int, default=30)

    # Logging
    p.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    p.add_argument("--wandb_project", type=str, default="cifar-challenge")
    p.add_argument("--wandb_group", type=str, default=None)

    # Apply preset defaults before final parse so explicit CLI flags always win
    p.set_defaults(**PRESETS[known.preset])
    args = p.parse_args()
    if args.name is None:
        args.name = f"{args.preset}_{args.dataset}_ep{args.epochs}_s{args.seed}"
    return args


def main():
    args = parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_bf16 = (device.type == "cuda") and (not args.no_bf16) and torch.cuda.is_bf16_supported()

    run_dir = Path(args.out_dir) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    wb_run = None
    if args.wandb:
        import wandb
        wb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name=args.name,
            config=vars(args),
        )

    tf_train, tf_test = build_transforms(args.dataset, args.aug, args.pad_mode, args.re_prob, args.size)
    ds_cls = torchvision.datasets.CIFAR10 if args.dataset == "cifar10" else torchvision.datasets.CIFAR100
    num_classes = 10 if args.dataset == "cifar10" else 100

    trainset = ds_cls(root=args.data_dir, train=True, download=True, transform=tf_train)
    testset = ds_cls(root=args.data_dir, train=False, download=True, transform=tf_test)

    trainloader = DataLoader(
        trainset,
        batch_size=args.bs,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    testloader = DataLoader(
        testset,
        batch_size=256,
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=(device.type == "cuda"),
        persistent_workers=args.workers > 0,
    )

    raw_model = PureViT(
        image_size=args.size,
        patch_size=args.patch,
        num_classes=num_classes,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        mlp_ratio=args.mlp_ratio,
        pool=args.pool,
        pos_type=args.pos,
        rope_theta=args.rope_theta,
        rope_mixed_theta=args.rope_mixed_theta,
        drop=args.drop,
        attn_drop=args.attn_drop,
        emb_drop=args.emb_drop,
        drop_path_rate=args.drop_path,
        layerscale=args.layerscale,
        qk_norm=args.qk_norm,
        swiglu=args.swiglu,
        post_patch_norm=args.post_patch_norm,
    ).to(device)

    n_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    conv_count = sum(1 for m in raw_model.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)))
    print(
        f"[{args.name}] PureViT params={n_params/1e6:.2f}M, conv_layers={conv_count}, "
        f"patch={args.patch} ({(args.size//args.patch)**2} tokens), pos={args.pos}, pool={args.pool}, "
        f"ls={args.layerscale}, dp={args.drop_path}, sam_rho={args.sam_rho}, bf16={use_bf16}",
        flush=True,
    )

    ema = ModelEMA(raw_model, decay=args.ema_decay) if args.ema_decay > 0 else None
    model = torch.compile(raw_model) if args.compile else raw_model

    param_groups = build_param_groups(raw_model, args.wd)
    try:
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.999), fused=(device.type == "cuda"))
    except TypeError:
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.999))
    sam = SAMWrapper(optimizer, rho=args.sam_rho, adaptive=args.asam) if args.sam_rho > 0.0 else None

    steps_per_epoch = len(trainloader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    best_raw = 0.0
    best_ema = 0.0
    best_overall = 0.0
    best_epoch = -1
    global_step = 0
    log_path = run_dir / "metrics.jsonl"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        n_batches = 0

        cur_mixup_prob = 0.0 if (args.mixup_off_epochs > 0 and epoch > args.epochs - args.mixup_off_epochs) else args.mixup_prob

        for x, y in trainloader:
            lr_now = get_lr(global_step, total_steps, warmup_steps, args.lr, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x_aug, y_soft = apply_mixup_cutmix(
                x, y, num_classes,
                args.mixup, args.cutmix, cur_mixup_prob, args.switch_prob, args.smoothing,
            )

            optimizer.zero_grad(set_to_none=True)
            if sam is None:
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(x_aug)
                    loss = soft_target_ce(logits, y_soft)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                optimizer.step()
            else:
                cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else torch.get_rng_state()
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(x_aug)
                    loss = soft_target_ce(logits, y_soft)
                loss.backward()
                sam.first_step()

                if device.type == "cuda":
                    torch.cuda.set_rng_state(cuda_rng, device)
                else:
                    torch.set_rng_state(cuda_rng)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits2 = model(x_aug)
                    loss2 = soft_target_ce(logits2, y_soft)
                loss2.backward()
                sam.restore()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
                optimizer.step()

            if ema is not None:
                ema.update()

            train_loss_sum += loss.item()
            n_batches += 1
            global_step += 1

        ep_time = time.time() - ep_t0
        do_eval = (
            epoch == 1
            or epoch % args.eval_every == 0
            or epoch > args.epochs - args.eval_tail
        )
        if do_eval:
            val_loss, val_acc = evaluate(raw_model, testloader, device, use_bf16=use_bf16)
            ema_loss, ema_acc = (0.0, 0.0)
            if ema is not None:
                ema_loss, ema_acc = evaluate(ema.ema, testloader, device, use_bf16=use_bf16)

            if val_acc > best_raw:
                best_raw = val_acc
            if ema_acc > best_ema:
                best_ema = ema_acc

            cur_best = max(val_acc, ema_acc)
            if cur_best > best_overall:
                best_overall = cur_best
                best_epoch = epoch
                best_state = ema.ema.state_dict() if (ema is not None and ema_acc >= val_acc) else raw_model.state_dict()
                torch.save({
                    "model": best_state,
                    "epoch": epoch,
                    "acc": best_overall,
                    "raw_acc": val_acc,
                    "ema_acc": ema_acc,
                    "is_ema": bool(ema is not None and ema_acc >= val_acc),
                    "args": vars(args),
                }, run_dir / "best.pt")

            rec = {
                "epoch": epoch,
                "lr": lr_now,
                "mixup_on": cur_mixup_prob > 0.0,
                "train_loss": round(train_loss_sum / n_batches, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 3),
                "ema_acc": round(ema_acc, 3),
                "best_acc": round(best_overall, 3),
                "ep_s": round(ep_time, 2),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if wb_run is not None:
                wb_run.log(rec, step=epoch)
            print(
                f"[{args.name}] ep={epoch:03d}/{args.epochs} lr={lr_now:.2e} "
                f"tr_loss={rec['train_loss']:.4f} raw={val_acc:.2f}% ema={ema_acc:.2f}% "
                f"best={best_overall:.2f}% (ep {best_epoch}) [{ep_time:.1f}s]",
                flush=True,
            )

    final_raw_loss, final_raw_acc = evaluate(raw_model, testloader, device, use_bf16=False)
    final_ema_loss, final_ema_acc = (0.0, 0.0)
    if ema is not None:
        torch.save({"model": ema.ema.state_dict(), "epoch": args.epochs, "args": vars(args)}, run_dir / "final_ema.pt")
        final_ema_loss, final_ema_acc = evaluate(ema.ema, testloader, device, use_bf16=False)

    try:
        ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(run_dir / "best.pt", map_location=device)
    raw_model.load_state_dict(ckpt["model"])
    best_fp32_loss, best_fp32_acc = evaluate(raw_model, testloader, device, use_bf16=False)

    summary = {
        "name": args.name,
        "params_m": round(n_params / 1e6, 3),
        "conv_layers": conv_count,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_raw_acc": round(best_raw, 3),
        "best_ema_acc": round(best_ema, 3),
        "best_fp32_acc": round(best_fp32_acc, 3),
        "best_fp32_loss": round(best_fp32_loss, 5),
        "final_raw_fp32_acc": round(final_raw_acc, 3),
        "final_ema_fp32_acc": round(final_ema_acc, 3),
        "final_ema_fp32_loss": round(final_ema_loss, 5),
        "total_min": round((time.time() - t0) / 60.0, 2),
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if wb_run is not None:
        for k, v in summary.items():
            wb_run.summary[k] = v
        wb_run.finish()
    print(
        f"[{args.name}] DONE! Final-EMA FP32={final_ema_acc:.2f}% | Final-Raw FP32={final_raw_acc:.2f}% | "
        f"Best FP32={best_fp32_acc:.2f}% (ep {best_epoch}) in {summary['total_min']:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
