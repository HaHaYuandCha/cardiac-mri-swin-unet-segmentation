import argparse
import json
import os
import random
import sys
import time
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage
from skimage import morphology
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

from config import get_config
from networks.vision_transformer import SwinUnet as ViT_seg


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def normalize_mri(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    p_low, p_high = np.percentile(image, [0.5, 99.5])
    if p_high > p_low:
        image = np.clip(image, p_low, p_high)
        image = (image - p_low) / (p_high - p_low)
    else:
        max_v = image.max()
        min_v = image.min()
        if max_v > min_v:
            image = (image - min_v) / (max_v - min_v)
        else:
            image = np.zeros_like(image, dtype=np.float32)
    return image.astype(np.float32)


def generate_splits(dataset_dir="dataset", list_dir="lists/lists_Synapse", seed=42):
    os.makedirs(list_dir, exist_ok=True)
    internal_dir = os.path.join(dataset_dir, "internal_dataset")
    external_dir = os.path.join(dataset_dir, "external_dataset")

    internal_files = sorted([f[:-4] for f in os.listdir(internal_dir) if f.endswith(".npz")])
    external_files = sorted([f[:-4] for f in os.listdir(external_dir) if f.endswith(".npz")])

    rng = random.Random(seed)
    shuffled = internal_files.copy()
    rng.shuffle(shuffled)

    # Exact split sizes matching list.py: 895 internal_test, 419 val, remaining 2937 train
    test_in_list = sorted(shuffled[:895])
    val_list = sorted(shuffled[895 : 895 + 419])
    train_list = sorted(shuffled[895 + 419 :])

    splits = {
        "train": train_list,
        "val": val_list,
        "internal_test": test_in_list,
        "external_test": external_files,
    }
    for name, items in splits.items():
        with open(os.path.join(list_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(items))

    return {k: len(v) for k, v in splits.items()}


def random_augment(image: np.ndarray, label: np.ndarray):
    # Random 90-degree rotation + flip
    if random.random() > 0.5:
        k = random.randint(0, 3)
        image = np.rot90(image, k)
        label = np.rot90(label, k)
        axis = random.randint(0, 1)
        image = np.flip(image, axis=axis).copy()
        label = np.flip(label, axis=axis).copy()
    # Random small-angle rotation
    elif random.random() > 0.5:
        angle = random.randint(-20, 20)
        image = ndimage.rotate(image, angle, order=1, reshape=False, mode="constant", cval=0.0)
        label = ndimage.rotate(label, angle, order=0, reshape=False, mode="constant", cval=0)
    # Mild intensity jitter (gamma / contrast) for multi-vendor robustness
    if random.random() > 0.5:
        gamma = random.uniform(0.85, 1.15)
        image = np.clip(image, 0.0, 1.0) ** gamma
    return image.copy(), label.copy()


class CardiacMRIDataset(Dataset):
    def __init__(self, base_dir, list_dir, split, augment=False):
        self.base_dir = base_dir
        self.split = split
        self.augment = augment
        with open(os.path.join(list_dir, f"{split}.txt"), "r", encoding="utf-8") as f:
            self.sample_list = [line.strip() for line in f if line.strip()]

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        name = self.sample_list[idx]
        data = np.load(os.path.join(self.base_dir, f"{name}.npz"))
        image = normalize_mri(data["image"])
        label = np.rint(data["label"]).astype(np.int64)
        label = np.clip(label, 0, 3)

        if self.augment:
            image, label = random_augment(image, label)

        image_t = torch.from_numpy(image).unsqueeze(0).float()
        label_t = torch.from_numpy(label).long()
        return {"image": image_t, "label": label_t, "case_name": name}


class MultiClassDiceLoss(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.n_classes = n_classes

    def forward(self, logits, target):
        probs = torch.softmax(logits, dim=1)
        smooth = 1e-5
        loss = 0.0
        for c in range(self.n_classes):
            p = probs[:, c]
            t = (target == c).float()
            inter = torch.sum(p * t)
            denom = torch.sum(p * p) + torch.sum(t * t)
            loss += 1.0 - (2.0 * inter + smooth) / (denom + smooth)
        return loss / self.n_classes


def postprocess_prediction(pred: np.ndarray, num_classes: int = 4, min_size: int = 25) -> np.ndarray:
    """
    Anatomical & morphological post-processing for Cardiac MRI segmentation:
    1. For each foreground class (1: LV, 2: MYO, 3: RV), remove isolated small false-positive
       noise islands via connected component filtering (keep largest connected component).
    2. For blood-pool cavities (LV=1, RV=3), fill small internal prediction holes.
    3. Apply gentle morphological closing (disk radius=1) to smooth jagged boundaries.
    """
    cleaned = np.zeros_like(pred, dtype=np.int64)
    # Process MYO first, then LV and RV so cavities remain cleanly enclosed
    order = [2, 3, 1]
    selem = morphology.disk(1)
    for c in order:
        mask = pred == c
        if not mask.any():
            continue
        # Connected component filtering: keep largest component (if >= min_size)
        labeled, num_feat = ndimage.label(mask)
        if num_feat > 1:
            sizes = ndimage.sum(mask, labeled, range(1, num_feat + 1))
            max_idx = int(np.argmax(sizes)) + 1
            if sizes[max_idx - 1] >= min_size:
                mask = labeled == max_idx
            else:
                mask = np.zeros_like(mask, dtype=bool)
        elif mask.sum() < min_size:
            mask = np.zeros_like(mask, dtype=bool)

        if not mask.any():
            continue

        # Smooth boundary
        mask = morphology.binary_closing(mask, selem)
        # Fill internal holes only for ventricular cavities (LV=1, RV=3), NOT myocardium ring (2)
        if c in (1, 3):
            mask = ndimage.binary_fill_holes(mask)

        cleaned[mask] = c
    return cleaned


def compute_hd95(pred_bin: np.ndarray, gt_bin: np.ndarray):
    pred_bin = pred_bin.astype(bool)
    gt_bin = gt_bin.astype(bool)
    if not pred_bin.any() or not gt_bin.any():
        return np.nan
    pred_border = pred_bin ^ ndimage.binary_erosion(pred_bin)
    gt_border = gt_bin ^ ndimage.binary_erosion(gt_bin)
    if not pred_border.any():
        pred_border = pred_bin
    if not gt_border.any():
        gt_border = gt_bin
    dt_gt = ndimage.distance_transform_edt(~gt_border)
    dt_pred = ndimage.distance_transform_edt(~pred_border)
    d1 = dt_gt[pred_border]
    d2 = dt_pred[gt_border]
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def accumulate_metrics(preds, gts, num_classes=4, compute_hd=True):
    """
    Compute comprehensive segmentation metrics across all slices:
    - Overall pixel Accuracy
    - Per-class & Macro Precision, Recall (Sensitivity), Specificity, Dice, IoU, HD95
    """
    tp = np.zeros(num_classes, dtype=np.float64)
    fp = np.zeros(num_classes, dtype=np.float64)
    fn = np.zeros(num_classes, dtype=np.float64)
    tn = np.zeros(num_classes, dtype=np.float64)
    hd95_lists = {c: [] for c in range(1, num_classes)}
    case_dice_lists = {c: [] for c in range(1, num_classes)}

    total_correct = 0
    total_pixels = 0

    for pred, gt in zip(preds, gts):
        total_correct += int((pred == gt).sum())
        total_pixels += pred.size
        for c in range(1, num_classes):
            p = pred == c
            g = gt == c
            tp_c = float(np.logical_and(p, g).sum())
            fp_c = float(np.logical_and(p, ~g).sum())
            fn_c = float(np.logical_and(~p, g).sum())
            tn_c = float(np.logical_and(~p, ~g).sum())
            tp[c] += tp_c
            fp[c] += fp_c
            fn[c] += fn_c
            tn[c] += tn_c

            if g.any() and p.any():
                case_dice_lists[c].append(2.0 * tp_c / (2.0 * tp_c + fp_c + fn_c))
                if compute_hd:
                    hd = compute_hd95(p, g)
                    if not np.isnan(hd):
                        hd95_lists[c].append(hd)
            elif g.any() and not p.any():
                case_dice_lists[c].append(0.0)

    eps = 1e-8
    per_class = {}
    class_names = {1: "LV", 2: "MYO", 3: "RV"}
    for c in range(1, num_classes):
        prec = tp[c] / (tp[c] + fp[c] + eps)
        rec = tp[c] / (tp[c] + fn[c] + eps)
        spec = tn[c] / (tn[c] + fp[c] + eps)
        dice = (2.0 * tp[c]) / (2.0 * tp[c] + fp[c] + fn[c] + eps)
        iou = tp[c] / (tp[c] + fp[c] + fn[c] + eps)
        acc_c = (tp[c] + tn[c]) / (tp[c] + tn[c] + fp[c] + fn[c] + eps)
        hd95_val = float(np.mean(hd95_lists[c])) if hd95_lists[c] else 0.0
        case_dice = float(np.mean(case_dice_lists[c])) if case_dice_lists[c] else 0.0
        per_class[class_names[c]] = {
            "accuracy": round(acc_c, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "sensitivity": round(rec, 4),
            "specificity": round(spec, 4),
            "dice": round(dice, 4),
            "case_dice": round(case_dice, 4),
            "iou": round(iou, 4),
            "hd95": round(hd95_val, 3),
        }

    # Foreground union (any cardiac structure vs background)
    fg_tp = tp[1:].sum()
    fg_fp = fp[1:].sum()
    fg_fn = fn[1:].sum()
    fg_tn = tn[1:].sum()

    overall_pixel_acc = total_correct / (total_pixels + eps)
    macro_precision = float(np.mean([per_class[k]["precision"] for k in ("LV", "MYO", "RV")]))
    macro_recall = float(np.mean([per_class[k]["recall"] for k in ("LV", "MYO", "RV")]))
    macro_specificity = float(np.mean([per_class[k]["specificity"] for k in ("LV", "MYO", "RV")]))
    macro_dice = float(np.mean([per_class[k]["dice"] for k in ("LV", "MYO", "RV")]))
    macro_case_dice = float(np.mean([per_class[k]["case_dice"] for k in ("LV", "MYO", "RV")]))
    macro_iou = float(np.mean([per_class[k]["iou"] for k in ("LV", "MYO", "RV")]))
    macro_hd95 = float(np.mean([per_class[k]["hd95"] for k in ("LV", "MYO", "RV")]))

    return {
        "accuracy": round(overall_pixel_acc, 4),
        "precision": round(macro_precision, 4),
        "recall": round(macro_recall, 4),
        "sensitivity": round(macro_recall, 4),
        "specificity": round(macro_specificity, 4),
        "dice": round(macro_dice, 4),
        "case_dice": round(macro_case_dice, 4),
        "iou": round(macro_iou, 4),
        "hd95": round(macro_hd95, 3),
        "per_class": per_class,
    }


@torch.no_grad()
def evaluate_loader(model, loader, device, compute_hd=True, save_samples_path=None, max_samples=8):
    model.eval()
    raw_preds, post_preds, gts = [], [], []
    saved_samples = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].numpy()
        names = batch["case_name"]

        with torch.amp.autocast("cuda"):
            logits = model(images)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

        for i in range(preds.shape[0]):
            p_raw = preds[i].astype(np.int64)
            p_post = postprocess_prediction(p_raw)
            g = labels[i].astype(np.int64)
            raw_preds.append(p_raw)
            post_preds.append(p_post)
            gts.append(g)

            if save_samples_path is not None and len(saved_samples) < max_samples:
                # Pick informative slices that have all 3 foreground classes
                if len(np.unique(g)) == 4 and (g > 0).sum() > 800:
                    img_np = batch["image"][i, 0].numpy()
                    saved_samples.append({
                        "case_name": names[i],
                        "image": img_np,
                        "gt": g,
                        "raw_pred": p_raw,
                        "post_pred": p_post,
                    })

    raw_metrics = accumulate_metrics(raw_preds, gts, compute_hd=compute_hd)
    post_metrics = accumulate_metrics(post_preds, gts, compute_hd=compute_hd)

    if save_samples_path is not None and saved_samples:
        os.makedirs(os.path.dirname(save_samples_path), exist_ok=True)
        np.savez_compressed(
            save_samples_path,
            case_names=np.array([s["case_name"] for s in saved_samples]),
            images=np.stack([s["image"] for s in saved_samples]),
            gts=np.stack([s["gt"] for s in saved_samples]),
            raw_preds=np.stack([s["raw_pred"] for s in saved_samples]),
            post_preds=np.stack([s["post_pred"] for s in saved_samples]),
        )

    return raw_metrics, post_metrics


def build_model(cfg_path="configs/swin_tiny_patch4_window7_224_lite.yaml", img_size=224, num_classes=4, batch_size=24):
    dummy_args = SimpleNamespace(
        cfg=cfg_path,
        opts=None,
        batch_size=batch_size,
        zip=False,
        cache_mode="part",
        resume=None,
        accumulation_steps=None,
        use_checkpoint=False,
        amp_opt_level="O1",
        tag=None,
        eval=False,
        throughput=False,
    )
    config = get_config(dummy_args)
    model = ViT_seg(config, img_size=img_size, num_classes=num_classes)

    # Load pretrained Swin-T weights safely (PyTorch 2.6+ weights_only=False compatibility)
    pretrained_path = config.MODEL.PRETRAIN_CKPT
    if pretrained_path and os.path.exists(pretrained_path):
        print(f"Loading pretrained weights from {pretrained_path}")
        pretrained_dict = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        if "model" in pretrained_dict:
            pretrained_dict = pretrained_dict["model"]
        model_dict = model.swin_unet.state_dict()
        full_dict = dict(pretrained_dict)
        for k, v in pretrained_dict.items():
            if "layers." in k:
                current_layer_num = 3 - int(k[7:8])
                current_k = "layers_up." + str(current_layer_num) + k[8:]
                full_dict[current_k] = v
        filtered = {}
        for k, v in full_dict.items():
            if k in model_dict and v.shape == model_dict[k].shape:
                filtered[k] = v
        msg = model.swin_unet.load_state_dict(filtered, strict=False)
        print(f"Loaded {len(filtered)}/{len(model_dict)} pretrained parameter tensors. Missing: {len(msg.missing_keys)}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="./output")
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    split_counts = generate_splits(seed=args.seed)
    print(f"Dataset splits generated: {split_counts}")

    train_ds = CardiacMRIDataset("dataset/internal_dataset", "lists/lists_Synapse", "train", augment=True)
    val_ds = CardiacMRIDataset("dataset/internal_dataset", "lists/lists_Synapse", "val", augment=False)
    test_in_ds = CardiacMRIDataset("dataset/internal_dataset", "lists/lists_Synapse", "internal_test", augment=False)
    test_out_ds = CardiacMRIDataset("dataset/external_dataset", "lists/lists_Synapse", "external_test", augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    test_in_loader = DataLoader(test_in_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    test_out_loader = DataLoader(test_out_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(batch_size=args.batch_size).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Swin-Unet total parameters: {total_params:,} ({total_params/1e6:.2f}M)")

    ce_loss_fn = nn.CrossEntropyLoss()
    dice_loss_fn = MultiClassDiceLoss(n_classes=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda")

    history = {
        "config": {
            "model": "Swin-Unet (Swin-Tiny, patch4, window7, 224x224)",
            "dataset": "MICCAI 2020 M&Ms Cardiac MRI",
            "splits": split_counts,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "optimizer": "AdamW + CosineAnnealingLR",
            "loss": "0.4 * CrossEntropy + 0.6 * MultiClassDiceLoss",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "pytorch_version": torch.__version__,
            "total_params": total_params,
        },
        "train_loss": [],
        "lr": [],
        "epoch_eval": [],
    }

    best_val_dice = 0.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_ce = 0.0
        ep_dice = 0.0
        t0 = time.time()

        for batch in train_loader:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss_ce = ce_loss_fn(outputs, labels)
                loss_dice = dice_loss_fn(outputs, labels)
                loss = 0.4 * loss_ce + 0.6 * loss_dice

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            ep_loss += loss.item()
            ep_ce += loss_ce.item()
            ep_dice += loss_dice.item()

        scheduler.step()
        n_batches = len(train_loader)
        avg_loss = ep_loss / n_batches
        avg_ce = ep_ce / n_batches
        avg_dice = ep_dice / n_batches
        cur_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append({
            "epoch": epoch,
            "total_loss": round(avg_loss, 5),
            "ce_loss": round(avg_ce, 5),
            "dice_loss": round(avg_dice, 5),
        })
        history["lr"].append(cur_lr)

        if epoch % 10 == 0 or epoch == args.epochs:
            val_raw, val_post = evaluate_loader(model, val_loader, device, compute_hd=True)
            history["epoch_eval"].append({
                "epoch": epoch,
                "raw": val_raw,
                "post": val_post,
            })
            if val_post["dice"] >= best_val_dice:
                best_val_dice = val_post["dice"]
                best_epoch = epoch
                torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pth"))

            elapsed = time.time() - start_time
            print(
                f"[Epoch {epoch:3d}/{args.epochs}] loss={avg_loss:.4f} lr={cur_lr:.6f} ({time.time()-t0:.1f}s, total {elapsed/60:.1f}m)\n"
                f"   VAL RAW : Acc={val_raw['accuracy']:.4f} Prec={val_raw['precision']:.4f} Rec={val_raw['recall']:.4f} "
                f"Spec={val_raw['specificity']:.4f} Dice={val_raw['dice']:.4f} IoU={val_raw['iou']:.4f} HD95={val_raw['hd95']:.2f}\n"
                f"   VAL POST: Acc={val_post['accuracy']:.4f} Prec={val_post['precision']:.4f} Rec={val_post['recall']:.4f} "
                f"Spec={val_post['specificity']:.4f} Dice={val_post['dice']:.4f} IoU={val_post['iou']:.4f} HD95={val_post['hd95']:.2f}",
                flush=True,
            )
            # Save intermediate JSON so progress is always persisted
            with open(os.path.join(args.output_dir, "experiment_results.json"), "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2, ensure_ascii=False)
        elif epoch % 5 == 0 or epoch == 1:
            print(f"[Epoch {epoch:3d}/{args.epochs}] loss={avg_loss:.4f} (ce={avg_ce:.4f}, dice={avg_dice:.4f}) lr={cur_lr:.6f} ({time.time()-t0:.1f}s)", flush=True)

    # Save final checkpoint
    torch.save(model.state_dict(), os.path.join(args.output_dir, f"epoch_{args.epochs}.pth"))

    # Load best checkpoint for internal & external test evaluation
    print(f"\nLoading best model from epoch {best_epoch} (val post Dice={best_val_dice:.4f}) for final testing...", flush=True)
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pth"), map_location=device, weights_only=True))

    print("Evaluating Internal Test Set (n=895)...", flush=True)
    test_in_raw, test_in_post = evaluate_loader(
        model, test_in_loader, device, compute_hd=True,
        save_samples_path=os.path.join(args.output_dir, "samples_internal.npz"), max_samples=8
    )
    print(f"INTERNAL TEST RAW : {json.dumps(test_in_raw, ensure_ascii=False)}", flush=True)
    print(f"INTERNAL TEST POST: {json.dumps(test_in_post, ensure_ascii=False)}", flush=True)

    print("Evaluating External Test Set (n=835)...", flush=True)
    test_out_raw, test_out_post = evaluate_loader(
        model, test_out_loader, device, compute_hd=True,
        save_samples_path=os.path.join(args.output_dir, "samples_external.npz"), max_samples=8
    )
    print(f"EXTERNAL TEST RAW : {json.dumps(test_out_raw, ensure_ascii=False)}", flush=True)
    print(f"EXTERNAL TEST POST: {json.dumps(test_out_post, ensure_ascii=False)}", flush=True)

    history["best_epoch"] = best_epoch
    history["training_time_sec"] = round(time.time() - start_time, 1)
    history["internal_test"] = {"raw": test_in_raw, "post": test_in_post}
    history["external_test"] = {"raw": test_out_raw, "post": test_out_post}

    with open(os.path.join(args.output_dir, "experiment_results.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"\nAll done in {(time.time()-start_time)/60:.2f} minutes! Results saved to {args.output_dir}/experiment_results.json", flush=True)


if __name__ == "__main__":
    main()
