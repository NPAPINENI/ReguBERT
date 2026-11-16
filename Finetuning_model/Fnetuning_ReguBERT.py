#!/usr/bin/env python3
import os, argparse, numpy as np, pandas as pd, torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (BertModel, AdamW, get_linear_schedule_with_warmup,
                          AutoTokenizer)
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             recall_score, precision_score, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

# ────────────────────────────── Arguments ────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--model_name", default="zhihan1996/DNABERT-2-117M")
    p.add_argument("--num_classes", type=int, default=2)
    p.add_argument("--num_additional_features", type=int, required=True,
                   help="Per-base features length (columns in feature TSV). Typically equals sequence length in bp.")
    p.add_argument("--feature_prefix", default="sequence")

    # Hard cap for how many characters any single BPE token may span.
    p.add_argument("--max_chars_per_token", type=int, default=30,
                   help="Insert word boundaries so no BPE token can span > this many characters.")

    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--learning_rate", type=float, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--hidden_dropout_prob", type=float, default=0.1)
    p.add_argument("--feature_projection_dim", type=int, required=True)
    p.add_argument("--freeze_bert", action="store_true")

    # --- train_file no longer hard-required: not needed for --test_only ---
    p.add_argument("--train_file", default=None,
                   help="Required unless --test_only is set.")
    p.add_argument("--dev_file", required=True,
                   help="Used for training eval. Not used when --test_only is set.")

    # --- added: separate test file for prediction, kept distinct from dev_file ---
    p.add_argument("--test_file", default=None,
                   help="Prediction input when --test_only is set "
                        "(its matching {feature_prefix}_test.tsv, e.g. sequence_test.tsv, "
                        "is auto-discovered via feature_path()). Required when --test_only is set.")

    p.add_argument("--output_dir", default="results")
    p.add_argument("--warmup_proportion", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb_project", default=None)
    p.add_argument("--wandb_tags", nargs="+", default=None)
    p.add_argument("--tb_log_dir", default="tensorboard")
    p.add_argument("--summary_dir", default="summaries")
    p.add_argument("--logging_steps", type=int, default=100)
    p.add_argument("--save_steps", type=int, default=5000)
    p.add_argument("--eval_steps", type=int, default=2000)
    p.add_argument("--n_gpu", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--require_cuda", action="store_true",
                   help="Exit if CUDA is not available / model not on GPU")
    p.add_argument("--amp", action="store_true",
                   help="Enable mixed precision (recommended on A40)")

    # === added for prediction ===================================================
    p.add_argument("--test_only", action="store_true",
                   help="Skip training entirely. Load --checkpoint_path and run inference "
                        "on --dev_file (auto-paired with its sequence_dev.tsv), writing predictions.tsv.")
    p.add_argument("--checkpoint_path", default=None,
                   help="Path to a trained best_model.pt. Required when --test_only is set.")
    # =============================================================================

    return p.parse_args()

# ──────────────────── Data helpers / Dataset ─────────────────────────
def feature_path(seq_label_path, prefix):
    base  = os.path.dirname(seq_label_path)
    split = os.path.basename(seq_label_path).split(".")[0]   # train / dev
    return os.path.join(base, f"{prefix}_{split}.tsv")


def load_split(seq_path, feat_path, n_feat, sep="\t"):
    df_seq  = pd.read_csv(seq_path,  sep=sep).dropna(subset=["Sequence", "Label"])
    df_feat = pd.read_csv(feat_path, sep=sep).dropna(how="all")

    if df_feat.shape[1] != n_feat:
        raise ValueError(f"{feat_path}: expected {n_feat} cols, got {df_feat.shape[1]}")
    if len(df_seq) != len(df_feat):
        raise ValueError(f"Row mismatch {len(df_seq)} vs {len(df_feat)}")

    return (df_seq["Sequence"].values,
            df_feat.values.astype(np.float32),
            df_seq["Label"].astype(int).values)


class DNADatasetWithFeatures(Dataset):
    """
    Tokenizes the full DNA sequence as a single unit while enforcing a
    maximum BPE token width of `max_chars_per_token` characters.
    """

    def __init__(self, seqs, feats, labels, tokenizer,
                 max_chars_per_token, per_base_feat_len):
        self.seqs         = seqs
        self.feats        = feats
        self.labels       = labels
        self.tok          = tokenizer
        self.k            = int(max_chars_per_token)
        self.per_base_len = int(per_base_feat_len)

        if self.k <= 0:
            raise ValueError("--max_chars_per_token must be > 0")

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq          = self.seqs[idx]
        per_base_feat = torch.tensor(self.feats[idx], dtype=torch.float32)

        seq_len = len(seq)
        if self.per_base_len != seq_len:
            if self.per_base_len < seq_len:
                pad = torch.zeros(seq_len - self.per_base_len, dtype=torch.float32)
                per_base_feat = torch.cat([per_base_feat, pad], dim=0)
            else:
                per_base_feat = per_base_feat[:seq_len]

        words = [seq[i:i + self.k] for i in range(0, seq_len, self.k)]

        enc = self.tok(
            words,
            is_split_into_words=True,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=True,
            return_offsets_mapping=True,
            return_tensors="pt"
        )

        input_ids = enc["input_ids"].squeeze(0)
        attn_mask = enc["attention_mask"].squeeze(0)
        offsets   = enc["offset_mapping"].squeeze(0)
        word_ids  = enc.word_ids(batch_index=0)

        pooled = []
        L = input_ids.size(0)

        for t in range(L):
            if attn_mask[t].item() == 0:
                pooled.append(0.0)
                continue

            wid = word_ids[t]
            if wid is None:
                pooled.append(0.0)
                continue

            start_in_word, end_in_word = offsets[t].tolist()
            if end_in_word <= start_in_word:
                pooled.append(0.0)
                continue

            abs_s = max(0, min(len(per_base_feat), wid * self.k + int(start_in_word)))
            abs_e = max(0, min(len(per_base_feat), wid * self.k + int(end_in_word)))

            if abs_e <= abs_s:
                pooled.append(0.0)
            else:
                pooled.append(per_base_feat[abs_s:abs_e].mean().item())

        pooled_feats = torch.tensor(pooled, dtype=torch.float32)

        return dict(
            input_ids      = input_ids,
            attention_mask = attn_mask,
            features_token = pooled_feats,
            labels         = torch.tensor(int(self.labels[idx]), dtype=torch.long),
        )


# ───────────────────────────── Collator ──────────────────────────────────
def token_aligned_collate(batch, pad_token_id: int, pad_to_multiple_of: int = 8):
    bs      = len(batch)
    lengths = [item["input_ids"].size(0) for item in batch]
    max_len = max(lengths)

    if pad_to_multiple_of and (max_len % pad_to_multiple_of != 0):
        max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
    feat_tok  = torch.zeros((bs, max_len), dtype=torch.float32)
    labels    = torch.empty((bs,),         dtype=torch.long)

    for i, item in enumerate(batch):
        L = item["input_ids"].size(0)
        input_ids[i, :L] = item["input_ids"]
        attn_mask[i, :L] = item["attention_mask"]
        feat_tok[i,  :L] = item["features_token"]
        labels[i]        = item["labels"]

    return {
        "input_ids":      input_ids,
        "attention_mask": attn_mask,
        "features_token": feat_tok,
        "labels":         labels,
    }


# ─────────────────────────────── Model ───────────────────────────────────
class DNABERTTokenAlignedFusion(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.dna_enc = BertModel.from_pretrained(args.model_name)

        if args.freeze_bert:
            for p in self.dna_enc.parameters():
                p.requires_grad = False

        H = self.dna_enc.config.hidden_size

        self.feat_proj = nn.Sequential(
            nn.Linear(1, args.feature_projection_dim),
            nn.ReLU(),
            nn.Linear(args.feature_projection_dim, H),
            nn.LayerNorm(H),
        )

        self.fuse = nn.Sequential(
            nn.Linear(2 * H, H),
            nn.ReLU(),
            nn.Dropout(args.hidden_dropout_prob),
        )

        self.classifier = nn.Sequential(
            nn.Linear(H, 384),
            nn.ReLU(),
            nn.Dropout(args.hidden_dropout_prob),
            nn.Linear(384, args.num_classes),
        )

    def forward(self, input_ids, attention_mask, features_token):
        dna = self.dna_enc(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state

        feat_hid = self.feat_proj(features_token.unsqueeze(-1))
        fused = self.fuse(torch.cat([dna, feat_hid], dim=-1))

        mask   = attention_mask.unsqueeze(-1).float()
        denom  = mask.sum(dim=1).clamp(min=1.0)
        pooled = (fused * mask).sum(dim=1) / denom

        return self.classifier(pooled)


# ───────────────────────────── Metrics ────────────────────────────────────
def calc_metrics(y, yhat):
    return dict(
        accuracy  = accuracy_score(y, yhat),
        f1        = f1_score(y, yhat, average="weighted"),
        mcc       = matthews_corrcoef(y, yhat),
        recall    = recall_score(y, yhat, average="weighted"),
        precision = precision_score(y, yhat, average="weighted"),
    )


# ──────────────────── Confusion matrix figure ─────────────────────────────
def confusion_matrix_figure(y_true, y_pred, class_names, title_prefix="Dev"):
    cm       = confusion_matrix(y_true, y_pred)
    row_sums = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class_acc = np.where(row_sums > 0,
                                 cm.diagonal() / row_sums.squeeze(), 0.0)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true,   y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true,       y_pred, average="weighted", zero_division=0)

    labels = np.asarray(
        ["{0:0.0f}".format(v) for v in cm.flatten()]
    ).reshape(cm.shape)

    fig = plt.figure(figsize=(8, 8))
    ax  = sns.heatmap(cm, annot=labels, fmt="", cbar=True, square=True)
    ax.set_xlabel("\nPredicted")
    ax.set_ylabel("Actual")
    ax.set_xticklabels(class_names, rotation=0)
    ax.set_yticklabels(class_names, rotation=0)

    if len(class_names) == 2:
        title = (
            f"Accuracy for predicting {class_names[1]} [class 1] = "
            f"{100 * per_class_acc[1]:.2f}%\n"
            f"Accuracy for predicting {class_names[0]} [class 0] = "
            f"{100 * per_class_acc[0]:.2f}%\n"
            f"Overall Accuracy: {acc:.3f};  Precision: {prec:.3f};  "
            f"Recall: {rec:.3f};  F1: {f1:.3f}.\n"
        )
    else:
        pcs = "  ".join(
            [f"{cls}: {100 * a:.2f}%"
             for cls, a in zip(class_names, per_class_acc)]
        )
        title = (
            f"Per-class Accuracies — {pcs}\n"
            f"Overall Accuracy: {acc:.3f};  Precision: {prec:.3f};  "
            f"Recall: {rec:.3f};  F1: {f1:.3f}.\n"
        )

    ax.set_title(title)
    fig.tight_layout()
    return fig


# ──────────────────── Train / evaluate helpers ───────────────────────────
def log_device(device, model):
    print("CUDA available:", torch.cuda.is_available())
    if device.type == "cuda":
        idx = torch.cuda.current_device()
        print(f"Running on CUDA device {idx}: {torch.cuda.get_device_name(idx)}")
        try:
            free, total = torch.cuda.mem_get_info()
            print(f"CUDA memory free/total: {free/1e9:.2f} / {total/1e9:.2f} GB")
        except Exception:
            pass
    else:
        print("Running on CPU.")
    print("Model device:", next(model.parameters()).device)


def run_epoch(model, dl, optim, sched, device,
              train=True, scaler=None, use_amp=False):
    model.train() if train else model.eval()
    loss_fn  = nn.CrossEntropyLoss()
    tot_loss = 0.0
    y_true, y_pred = [], []
    first       = True
    amp_enabled = (use_amp and device.type == "cuda")

    for batch in tqdm(dl, desc="Train" if train else "Eval"):
        ids    = batch["input_ids"].to(device,      non_blocking=True)
        mask   = batch["attention_mask"].to(device, non_blocking=True)
        featsT = batch["features_token"].to(device, non_blocking=True)
        labels = batch["labels"].to(device,         non_blocking=True)

        if first:
            print("Batch devices:",
                  ids.device, mask.device, featsT.device, labels.device,
                  "| model:", next(model.parameters()).device)
            first = False

        if train:
            optim.zero_grad(set_to_none=True)
            with autocast(enabled=amp_enabled):
                logits = model(ids, mask, featsT)
                loss   = loss_fn(logits, labels)
            if scaler and amp_enabled:
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
            if sched is not None:
                sched.step()
        else:
            with torch.no_grad():
                with autocast(enabled=amp_enabled):
                    logits = model(ids, mask, featsT)
                    loss   = loss_fn(logits, labels)

        tot_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        y_pred.extend(preds.detach().cpu().numpy())
        y_true.extend(labels.detach().cpu().numpy())

    return (tot_loss / max(1, len(dl)),
            calc_metrics(y_true, y_pred),
            y_true,
            y_pred)


# === added for prediction ====================================================
@torch.no_grad()
def predict_epoch(model, dl, device, use_amp=False):
    """
    Like run_epoch(train=False) but also returns per-class softmax
    probabilities, needed for writing a predictions.tsv.
    """
    model.eval()
    loss_fn     = nn.CrossEntropyLoss()
    tot_loss    = 0.0
    y_true, y_pred, all_probs = [], [], []
    amp_enabled = (use_amp and device.type == "cuda")

    for batch in tqdm(dl, desc="Predict"):
        ids    = batch["input_ids"].to(device,      non_blocking=True)
        mask   = batch["attention_mask"].to(device, non_blocking=True)
        featsT = batch["features_token"].to(device, non_blocking=True)
        labels = batch["labels"].to(device,         non_blocking=True)

        with autocast(enabled=amp_enabled):
            logits = model(ids, mask, featsT)
            loss   = loss_fn(logits, labels)

        tot_loss += loss.item()
        probs = F.softmax(logits.float(), dim=-1)
        preds = torch.argmax(logits, dim=1)

        y_pred.extend(preds.detach().cpu().numpy())
        y_true.extend(labels.detach().cpu().numpy())
        all_probs.append(probs.detach().cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, 0))
    return (tot_loss / max(1, len(dl)),
            calc_metrics(y_true, y_pred),
            y_true, y_pred, probs_arr)


def write_predictions(path, sequences, y_true, y_pred, probs, class_names):
    with open(path, "w") as out:
        prob_header = "\t".join(f"prob_{c}" for c in class_names)
        out.write(f"idx\tsequence\ttrue_label\tpredicted_label\t{prob_header}\n")
        for i, seq in enumerate(sequences):
            prob_str = "\t".join(f"{p:.4f}" for p in probs[i])
            out.write(f"{i}\t{seq}\t{y_true[i]}\t{y_pred[i]}\t{prob_str}\n")
# ==============================================================================


# ─────────────────────────── Training loop ───────────────────────────────
def train(model, train_dl, dev_dl, optim, sched, device, args):
    use_wandb   = args.wandb_project is not None
    class_names = [str(i) for i in range(args.num_classes)]

    if use_wandb:
        import wandb
        wandb.init(
            project = args.wandb_project,
            name    = os.path.basename(args.output_dir),
            dir     = os.getenv("WANDB_DIR", "./wandb"),
            tags    = args.wandb_tags,
            reinit  = True,
        )

    scaler = GradScaler(enabled=(args.amp and device.type == "cuda"))

    best_f1, best_epoch = 0.0, -1

    for epoch in range(1, args.epochs + 1):
        print(f"\n── Epoch {epoch}/{args.epochs} ───────────────────────────")

        tr_loss, tr_met, _,     _      = run_epoch(
            model, train_dl, optim, sched, device,
            train=True,  scaler=scaler, use_amp=args.amp)

        dv_loss, dv_met, dv_y, dv_yhat = run_epoch(
            model, dev_dl,   None,  None,  device,
            train=False, scaler=None,   use_amp=args.amp)

        print(f"  Train loss {tr_loss:.4f}  "
              f"acc {tr_met['accuracy']:.4f}  f1 {tr_met['f1']:.4f}")
        print(f"  Dev   loss {dv_loss:.4f}  "
              f"acc {dv_met['accuracy']:.4f}  f1 {dv_met['f1']:.4f}")

        if use_wandb:
            import wandb
            wandb.log({
                "epoch":      epoch,
                "train_loss": tr_loss,
                "train_f1":   tr_met["f1"],
                "train_acc":  tr_met["accuracy"],
                "dev_loss":   dv_loss,
                "dev_acc":    dv_met["accuracy"],
                "dev_mcc":    dv_met["mcc"],
                "dev_f1":     dv_met["f1"],
            })

            try:
                fig = confusion_matrix_figure(
                    dv_y, dv_yhat, class_names, title_prefix="Dev")
                wandb.log({"dev/confusion_matrix_image": wandb.Image(fig)})
                plt.close(fig)
            except Exception as e:
                print(f"[warn] W&B confusion matrix image logging failed: {e}")

        if dv_met["f1"] > best_f1:
            best_f1, best_epoch = dv_met["f1"], epoch
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save(model.state_dict(),
                       os.path.join(args.output_dir, "best_model.pt"))
            print("  ✓ Saved new best model")

    if use_wandb:
        import wandb
        wandb.finish()

    print(f"\nTraining finished — best dev F1 {best_f1:.4f} (epoch {best_epoch})")


# ───────────────────────────── Main ───────────────────────────────────────
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print("Visible GPUs:", os.environ.get("CUDA_VISIBLE_DEVICES", "None"))

    # === added for prediction: validate args up front =========================
    if args.test_only:
        if args.checkpoint_path is None:
            raise SystemExit("--test_only requires --checkpoint_path")
        if args.test_file is None:
            raise SystemExit("--test_only requires --test_file")
    else:
        if args.train_file is None:
            raise SystemExit("--train_file is required unless --test_only is set")
    # ============================================================================

    import sys as _sys

    _local_src = "/data/projects/env_transfer/DNABERT/src"

    _saved_transformers_modules = {
        k: v for k, v in _sys.modules.items()
        if k == "transformers" or k.startswith("transformers.")
    }
    for k in list(_saved_transformers_modules.keys()):
        del _sys.modules[k]

    _path_backup = _sys.path.copy()
    _sys.path = [p for p in _sys.path if p != _local_src]

    import transformers as _tv
    print(f"transformers path (installed): {_tv.__file__}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    _sys.path = _path_backup
    for k in list(_sys.modules.keys()):
        if k == "transformers" or k.startswith("transformers."):
            del _sys.modules[k]
    for k, v in _saved_transformers_modules.items():
        _sys.modules[k] = v

    if not tokenizer.is_fast:
        raise RuntimeError(
            f"Tokenizer loaded from {args.model_name} is not a fast tokenizer; "
            "this script requires offset_mapping/word_ids support."
        )
    print(f"Tokenizer type: {type(tokenizer).__name__} | is_fast: {tokenizer.is_fast}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.require_cuda and device.type != "cuda":
        raise SystemExit("CUDA not available; exiting because --require_cuda was set.")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if not args.amp:
            args.amp = True

    # === added for prediction: test_only branch — test.tsv/sequence_test.tsv ===
    # are picked up automatically via the SAME feature_path() logic already
    # used for training, so no new file-discovery code is needed here.
    if args.test_only:
        feat_test = feature_path(args.test_file, args.feature_prefix)
        print(f"[test_only] sequence file:  {args.test_file}")
        print(f"[test_only] feature file:   {feat_test}  (auto-paired via feature_path)")

        te_seq, te_feat, te_lab = load_split(
            args.test_file, feat_test, args.num_additional_features)

        test_ds = DNADatasetWithFeatures(
            te_seq, te_feat, te_lab, tokenizer,
            args.max_chars_per_token, args.num_additional_features)

        pad_id   = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        collator = lambda batch: token_aligned_collate(
            batch, pad_token_id=pad_id, pad_to_multiple_of=8)

        test_dl = DataLoader(
            test_ds, batch_size=args.batch_size,
            pin_memory=True, num_workers=args.num_workers, collate_fn=collator)

        model = DNABERTTokenAlignedFusion(args)
        state = torch.load(args.checkpoint_path, map_location=device)
        # best_model.pt was saved via torch.save(model.state_dict(), ...) in train();
        # also tolerate a dict-wrapped checkpoint with a 'model_state_dict' key.
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        model = model.to(device)
        log_device(device, model)

        loss, met, y_true, y_pred, probs = predict_epoch(model, test_dl, device, use_amp=args.amp)
        print(f"[test_only] loss={loss:.4f}  acc={met['accuracy']:.4f}  "
              f"f1={met['f1']:.4f}  mcc={met['mcc']:.4f}")

        os.makedirs(args.output_dir, exist_ok=True)
        out_path = os.path.join(args.output_dir, "predictions.tsv")
        class_names = [str(i) for i in range(args.num_classes)]
        write_predictions(out_path, te_seq, y_true, y_pred, probs, class_names)
        print(f"Predictions written to {out_path}")
        return
    # ============================================================================

    feat_train = feature_path(args.train_file, args.feature_prefix)
    feat_dev   = feature_path(args.dev_file,   args.feature_prefix)

    tr_seq, tr_feat, tr_lab = load_split(
        args.train_file, feat_train, args.num_additional_features)
    dv_seq, dv_feat, dv_lab = load_split(
        args.dev_file,   feat_dev,   args.num_additional_features)

    train_ds = DNADatasetWithFeatures(
        tr_seq, tr_feat, tr_lab, tokenizer,
        args.max_chars_per_token, args.num_additional_features)

    dev_ds = DNADatasetWithFeatures(
        dv_seq, dv_feat, dv_lab, tokenizer,
        args.max_chars_per_token, args.num_additional_features)

    pad_id   = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = lambda batch: token_aligned_collate(
        batch, pad_token_id=pad_id, pad_to_multiple_of=8)

    train_dl = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        pin_memory=True, num_workers=args.num_workers, collate_fn=collator)

    dev_dl = DataLoader(
        dev_ds, batch_size=args.batch_size,
        pin_memory=True, num_workers=args.num_workers, collate_fn=collator)

    model = DNABERTTokenAlignedFusion(args)

    if torch.cuda.device_count() > 1 and args.n_gpu > 1:
        print(f"Using {torch.cuda.device_count()} GPUs (DataParallel)")
        model = nn.DataParallel(model)

    model = model.to(device)
    if args.require_cuda and next(model.parameters()).device.type != "cuda":
        raise SystemExit("Model not on CUDA; exiting because --require_cuda was set.")

    log_device(device, model)

    optim = AdamW(model.parameters(),
                  lr=args.learning_rate,
                  weight_decay=args.weight_decay)

    tot_steps  = max(1, len(train_dl)) * args.epochs
    warm_steps = int(args.warmup_proportion * tot_steps)
    sched      = get_linear_schedule_with_warmup(optim, warm_steps, tot_steps)

    train(model, train_dl, dev_dl, optim, sched, device, args)


if __name__ == "__main__":
    main()
