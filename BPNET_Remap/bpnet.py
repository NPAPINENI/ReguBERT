#!/usr/bin/env python3
"""
BPNet Signal Regression Model
==============================
Predicts per-nucleotide ReMap ChIP-seq signal directly from DNA sequence —
just the regression piece, with the DNABERT-2 / ReguBERT classification
code set aside. Trains on sequences where real BigWig signal exists, then
predicts signal for any sequence (including alt alleles, where no BigWig
signal exists) for downstream tasks to consume.

  Step 1  TRAIN    : BPNet learns  ref_sequence -> real_remap_signal (BigWig)
  Step 2  GENERATE : trained BPNet predicts signal for ANY sequence
                     (ref or alt allele — no BigWig needed)

Modes
-----
  train     — train BPNet on (ref_seq, real_bigwig_signal) pairs
  generate  — use trained BPNet to produce predicted signals for ANY
              sequences (ref or alt — no BigWig needed)

Usage
-----
# Train the regression model on reference sequences + real BigWig signal
python bpnet_signal_predictor.py train \
    --input_tsv   /data/projects/CorePromoterPWM/bed/Human_1000bp_train.tsv \
    --bw_path     /data/projects/dna/DNABERT/examples/genome_ucsc/reMapDensity2022.bw \
    --signal_ckpt /data/projects/CorePromoterPWM/bpnet_remap_predictor.pt \
    --epochs 30 --batch_size 32 --lr 1e-3 \
    --n_filters 256 --n_res_layers 8

# Generate predicted signal for any sequences (ref or alt), no BigWig needed
python bpnet_signal_predictor.py generate \
    --input_tsv   /data/projects/CorePromoterPWM/bed/alt_allele_sequences.tsv \
    --signal_ckpt /data/projects/CorePromoterPWM/bpnet_remap_predictor.pt \
    --signals_out /data/projects/CorePromoterPWM/alt_predicted_signals.npy

Input TSV format
-----------------
  chromosome  start  end  sequence
  (chromosome/start/end are only needed for `train`, to pull the matching
   BigWig signal; `generate` only needs the `sequence` column.)

CLI flags are unchanged from the original alt_allele_regubert_predict.py
train/generate subcommands, so this is a drop-in replacement anywhere
those two modes were called (e.g. pred.sh).
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

try:
    import pyBigWig
    HAS_BIGWIG = True
except ImportError:
    HAS_BIGWIG = False


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  BPNET SIGNAL PREDICTOR (the regression model itself)
#     Dilated residual CNN  →  per-nucleotide ReMap signal
#     Trained on: ref_sequence + real BigWig signal
#     Used on:    any_sequence → predicted signal  (NO BigWig needed)
# ═══════════════════════════════════════════════════════════════════════════════

class DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, kernel_size: int = 3):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.conv = nn.Conv1d(channels, channels, kernel_size,
                              dilation=dilation, padding=pad, bias=False)
        self.bn   = nn.BatchNorm1d(channels)

    def forward(self, x):
        return x + F.gelu(self.bn(self.conv(x)))


class BPNetSignalPredictor(nn.Module):
    """
    Input : one-hot DNA  (B, 4, L)
    Output: per-nucleotide ReMap signal  (B, L)  in log1p scale internally
            (trained against log1p-transformed BigWig signal — raw ChIP-seq
            counts are heavily skewed, and plain MSE on that distribution
            tends to collapse toward predicting a low, near-constant value
            everywhere rather than learning real peaks; log1p keeps the
            loss well-behaved. generate_signals() inverts this with expm1
            before returning, so every caller still gets raw-scale output.)

    Architecture:
      stem (conv 21 bp, 256 filters)
      → 8 dilated residual blocks (dilation 1,2,4,8,16,32,64,128)
      → per-nucleotide head (conv 1x1 → Softplus)
    """
    def __init__(self, n_filters: int = 256, n_res_layers: int = 8,
                 stem_kernel: int = 21):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(4, n_filters, stem_kernel,
                      padding=stem_kernel // 2, bias=False),
            nn.BatchNorm1d(n_filters),
            nn.GELU(),
        )
        self.tower = nn.Sequential(*[
            DilatedResBlock(n_filters, dilation=2**i)
            for i in range(n_res_layers)
        ])
        self.head = nn.Sequential(
            nn.Conv1d(n_filters, 64, 1, bias=False),
            nn.GELU(),
            nn.Conv1d(64, 1, 1),
            nn.Softplus(),   # signal ≥ 0, smooth
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.tower(self.stem(x))).squeeze(1)  # (B, L)


# ═══════════════════════════════════════════════════════════════════════════════
# 2.  HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

_BASE = {'A':0,'C':1,'G':2,'T':3,'a':0,'c':1,'g':2,'t':3}

def one_hot(seq: str, max_len: int = None) -> np.ndarray:
    """(4, L) float32.  Optionally pad/truncate to max_len."""
    L   = len(seq) if max_len is None else max_len
    ohe = np.zeros((4, L), dtype=np.float32)
    for i, b in enumerate(seq[:L]):
        if b in _BASE:
            ohe[_BASE[b], i] = 1.0
    return ohe


def _map_chrom(chrom: str, bw) -> str:
    chroms = bw.chroms()
    if chrom in chroms:           return chrom
    alt = chrom[3:] if chrom.startswith("chr") else "chr" + chrom
    if alt in chroms:             return alt
    raise KeyError(f"Chromosome '{chrom}' not found in BigWig.")


def extract_bigwig_signal(chrom: str, start: int, end: int,
                           bw, region_len: int,
                           fill_missing: bool = True) -> np.ndarray:
    """
    Pull per-nucleotide signal from BigWig, return (region_len,) array.
    fill_missing=True  (default, unchanged behaviour) -> gaps / no-coverage
                        positions become 0.0, same as before.
    fill_missing=False -> gaps stay np.nan instead of being zeroed, so a
                        caller (e.g. fill_missing_signals below) can tell
                        "no data here" apart from a real, confirmed zero.
    """
    chrom  = _map_chrom(str(chrom), bw)
    clen   = bw.chroms()[chrom]
    s, e   = max(0, int(start)), min(int(end), clen)
    if e <= s:
        return (np.zeros(region_len, dtype=np.float32) if fill_missing
                else np.full(region_len, np.nan, dtype=np.float32))
    vals   = np.array(bw.values(chrom, s, e, numpy=True), dtype=np.float32)
    if fill_missing:
        vals = np.nan_to_num(vals, nan=0.0)
    if len(vals) < region_len:
        pad_val = 0.0 if fill_missing else np.nan
        vals = np.pad(vals, (0, region_len - len(vals)),
                      constant_values=pad_val)
    return vals[:region_len]


def load_tsv(path: str) -> pd.DataFrame:
    """Load TSV, normalise column names."""
    df = pd.read_csv(path, sep="\t")
    df = df.rename(columns={
        "chrom":      "chromosome",
        "Chromosome": "chromosome",
        "Chr":        "chromosome",
        "Start":      "start",
        "End":        "end",
        "Sequence":   "sequence",
        "seq":        "sequence",
    })
    if "sequence" in df.columns:
        df["sequence"] = df["sequence"].astype(str).str.upper()
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  TRAINING DATA + LOOP
# ═══════════════════════════════════════════════════════════════════════════════

class SignalTrainDataset(Dataset):
    """(seq, real_signal) pairs for BPNet training."""
    def __init__(self, seqs, signals, max_len: int):
        self.seqs    = seqs
        self.signals = signals
        self.max_len = max_len

    def __len__(self): return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx][:self.max_len]
        L   = len(seq)
        ohe = one_hot(seq, self.max_len)     # (4, max_len)
        sig = self.signals[idx][:L]
        # pad signal to max_len
        if L < self.max_len:
            sig = np.pad(sig, (0, self.max_len - L))
        return (torch.from_numpy(ohe),
                torch.from_numpy(sig.astype(np.float32)),
                L)                           # true length for loss mask


def signal_collate(batch):
    ohe, sig, lens = zip(*batch)
    return torch.stack(ohe), torch.stack(sig), torch.tensor(lens)


def train_bpnet(args):
    """Train BPNet signal predictor on ref sequences + real BigWig signals."""
    if not HAS_BIGWIG:
        sys.exit("pyBigWig not installed. Run: pip install pyBigWig")

    print("\n" + "="*60)
    print("  Training BPNet Signal Regression Model")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count()
    print(f"Device: {device}  ({n_gpus} GPU{'s' if n_gpus != 1 else ''} visible"
          f"{', CUDA_VISIBLE_DEVICES=' + os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ else ''})")
    print(f"Peak weighting: loss weight = 1 + {args.peak_weight} * sig "
          f"(sig in log1p scale){'  [disabled, uniform MSE]' if args.peak_weight == 0 else ''}")
    print(f"Gradient clip norm: {args.grad_clip} "
          f"(was hardcoded to 1.0 before peak_weight existed — raise this "
          f"if peak_weight stops visibly changing predictions)")

    # ── Load TSV ──────────────────────────────────────────────────────────
    df   = load_tsv(args.input_tsv)
    seqs = df["sequence"].tolist()
    print(f"Loaded {len(seqs)} reference sequences from {args.input_tsv}")

    # ── Extract real BigWig signals ───────────────────────────────────────
    print(f"Extracting real ReMap signals from BigWig: {args.bw_path}")
    signals = []
    with pyBigWig.open(args.bw_path) as bw:
        for _, row in tqdm(df.iterrows(), total=len(df),
                           desc="BigWig extraction"):
            chrom      = str(row["chromosome"])
            start      = int(row["start"])
            end        = int(row["end"])
            region_len = len(str(row["sequence"]))
            sig        = extract_bigwig_signal(chrom, start, end,
                                               bw, region_len)
            signals.append(np.log1p(sig))   # log1p scale — see the model's
                                             # docstring above for why

    # ── Peak-density diagnostic ──────────────────────────────────────────
    # How rare are the positions peak_weight is trying to compensate for?
    # Printed once, early, so a weight choice can be reasoned about instead
    # of guessed at blind — a weight that looks aggressive in isolation can
    # still be swamped if peaks are rare enough.
    all_raw = np.concatenate([np.expm1(s) for s in signals])
    print("Signal magnitude distribution (fraction of ALL positions above "
          "each raw-scale threshold):")
    for t in (0, 10, 50, 100, 500, 1000):
        frac = float((all_raw > t).mean())
        print(f"    > {t:>5}: {frac:8.4%}  "
              f"({int((all_raw > t).sum()):,} / {len(all_raw):,} positions)")

    # ── Train / val split ─────────────────────────────────────────────────
    n_val  = max(1, int(0.1 * len(seqs)))
    n_tr   = len(seqs) - n_val
    tr_seqs, val_seqs   = seqs[:n_tr],    seqs[n_tr:]
    tr_sigs, val_sigs   = signals[:n_tr], signals[n_tr:]

    max_len = args.max_seq_len
    tr_ds   = SignalTrainDataset(tr_seqs, tr_sigs, max_len)
    val_ds  = SignalTrainDataset(val_seqs, val_sigs, max_len)
    tr_dl   = DataLoader(tr_ds,  batch_size=args.batch_size, shuffle=True,
                         num_workers=4, collate_fn=signal_collate,
                         pin_memory=True)
    val_dl  = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=2, collate_fn=signal_collate,
                         pin_memory=True)

    # ── Model, optimizer, scheduler ───────────────────────────────────────
    model = BPNetSignalPredictor(
        n_filters    = args.n_filters,
        n_res_layers = args.n_res_layers,
    ).to(device)

    if n_gpus > 1:
        model = nn.DataParallel(model)
        print(f"Wrapped in nn.DataParallel across {n_gpus} GPUs — "
              f"--batch_size is split across them, so {args.batch_size} "
              f"total means ~{args.batch_size // n_gpus} per GPU per step")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"BPNet parameters: {n_params:,}")

    optim = torch.optim.Adam(model.parameters(), lr=args.lr,
                             weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=args.epochs)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        # ── train ─────────────────────────────────────────────────────────
        model.train()
        tr_loss = 0.0
        for ohe, sig, lens in tqdm(tr_dl,
                                    desc=f"Ep {epoch:3d}/{args.epochs} train",
                                    leave=False):
            ohe, sig = ohe.to(device), sig.to(device)

            optim.zero_grad(set_to_none=True)
            pred = model(ohe)
            # Peak-weighted MSE, computed PER SEQUENCE and then averaged
            # across the batch — not pooled across every position in the
            # batch. Pooling meant a batch's many peak-free sequences
            # diluted the one sequence that actually had a peak, since
            # peak_weight was only reweighting positions within a pool
            # shared by the whole batch (potentially tens of thousands of
            # positions), not giving each sequence an equal say the way
            # val_pearson_r already does per-sequence below.
            per_seq_losses = []
            for i, L in enumerate(lens):
                p = pred[i, :L]
                s = sig[i, :L]
                w = 1.0 + args.peak_weight * s
                per_seq_losses.append(
                    ((p - s) ** 2 * w).sum() / w.sum().clamp(1e-6))
            loss = torch.stack(per_seq_losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optim.step()
            tr_loss += loss.item()
        sched.step()

        # ── val ───────────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        pearson_r_list = []
        with torch.no_grad():
            for ohe, sig, lens in val_dl:
                ohe, sig = ohe.to(device), sig.to(device)
                pred = model(ohe)
                batch_seq_losses = []
                for i, L in enumerate(lens):
                    p = pred[i, :L]
                    s = sig[i, :L]
                    w = 1.0 + args.peak_weight * s
                    batch_seq_losses.append(
                        (((p - s) ** 2 * w).sum() / w.sum().clamp(1e-6)).item())
                    # per-sequence pearson r for interpretability
                    p_np, s_np = p.cpu().numpy(), s.cpu().numpy()
                    if s_np.std() > 1e-6:
                        pearson_r_list.append(float(np.corrcoef(p_np, s_np)[0, 1]))
                val_loss += float(np.mean(batch_seq_losses))

        tr_loss  /= max(1, len(tr_dl))
        val_loss /= max(1, len(val_dl))
        mean_r    = np.mean(pearson_r_list) if pearson_r_list else 0.0
        print(f"  Ep {epoch:3d}  "
              f"train_mse={tr_loss:.5f}  "
              f"val_mse={val_loss:.5f}  "
              f"val_pearson_r={mean_r:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": {
                    "n_filters":    args.n_filters,
                    "n_res_layers": args.n_res_layers,
                    "max_seq_len":  max_len,
                    "stem_kernel":  21,
                },
            }, args.signal_ckpt)
            print(f"    ✓ Saved best BPNet → {args.signal_ckpt}  "
                  f"(val_mse={best_val:.5f})")

    print(f"\nBPNet training complete. Best val MSE: {best_val:.5f}")
    print(f"Checkpoint: {args.signal_ckpt}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4.  SIGNAL GENERATION
#     Sequence (ref OR alt) → predicted per-nucleotide ReMap signal
#     NO BigWig needed — this is the regression model's actual output,
#     ready to hand off to whatever downstream task consumes it.
# ═══════════════════════════════════════════════════════════════════════════════

def load_bpnet(ckpt_path: str, device: torch.device) -> tuple:
    """Returns (model, max_seq_len)."""
    ckpt    = torch.load(ckpt_path, map_location=device)
    cfg     = ckpt.get("model_config", {})
    model   = BPNetSignalPredictor(
        n_filters    = cfg.get("n_filters",    256),
        n_res_layers = cfg.get("n_res_layers", 8),
        stem_kernel  = cfg.get("stem_kernel",  21),
    )
    state = ckpt.get("model_state_dict", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    max_len = cfg.get("max_seq_len", 1000)
    return model, max_len


@torch.no_grad()
def generate_signals(model: BPNetSignalPredictor,
                     seqs: list,
                     max_len: int,
                     device: torch.device,
                     batch_size: int = 32,
                     desc: str = "BPNet signal generation") -> list:
    """
    Core function: sequence strings → predicted per-nucleotide ReMap signal.
    Works for ANY sequence — ref allele, alt allele, mutant, synthetic.
    No BigWig needed.

    Returns list of np.ndarray, each shape (len(seq_i),).
    Signal is in raw (linear) scale. The model itself is trained against
    log1p-transformed BigWig signal (see BPNetSignalPredictor's docstring
    for why), so its raw output is in log1p scale; that's inverted here
    with expm1 before returning, so callers get signal values on the same
    scale as the original BigWig, same as before.
    """
    model.eval()
    all_signals = []
    for i in tqdm(range(0, len(seqs), batch_size), desc=desc):
        chunk  = seqs[i: i + batch_size]
        # one-hot encode each sequence, pad batch to same length
        ohe_list = [one_hot(s, max_len) for s in chunk]
        padded   = np.stack(ohe_list, axis=0)             # (B, 4, max_len)
        x        = torch.from_numpy(padded).to(device)
        pred     = model(x).cpu().numpy()                 # (B, max_len), log1p scale
        pred     = np.expm1(pred)                          # back to raw signal scale
        for j, s in enumerate(chunk):
            L = min(len(s), max_len)
            all_signals.append(pred[j, :L].copy())        # trim to true length
    return all_signals


def run_generate(args):
    """Mode: generate — produce predicted signals for sequences in TSV."""
    print("\n" + "="*60)
    print("  SIGNAL GENERATION (no BigWig needed)")
    print("="*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        print(f"Device: {device}  (CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']})")
    df     = load_tsv(args.input_tsv)
    seqs   = df["sequence"].tolist()
    print(f"Loaded {len(seqs)} sequences from {args.input_tsv}")

    model, max_len = load_bpnet(args.signal_ckpt, device)
    print(f"BPNet loaded from {args.signal_ckpt}  (max_len={max_len})")

    signals = generate_signals(model, seqs, max_len, device, args.batch_size)

    # Save as numpy object array (variable-length sequences)
    arr = np.empty(len(signals), dtype=object)
    for i, s in enumerate(signals):
        arr[i] = s
    np.save(args.signals_out, arr, allow_pickle=True)
    print(f"Saved {len(signals)} predicted signals → {args.signals_out}")

    # Quick summary
    mean_vals = [s.mean() for s in signals]
    print(f"Signal stats: mean={np.mean(mean_vals):.4f}  "
          f"max={max(s.max() for s in signals):.4f}  "
          f"min={min(s.min() for s in signals):.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  VARIANT SIGNAL FILLING
#     One sequence in, one signal out — real data where it exists,
#     BPNet prediction only where it's missing (whole sequence missing,
#     e.g. an alt allele; or just a gap, e.g. unmappable/blacklisted bp).
# ═══════════════════════════════════════════════════════════════════════════════

def fill_missing_signals(seqs: list,
                          real_signals: list,
                          model: BPNetSignalPredictor,
                          max_len: int,
                          device: torch.device,
                          batch_size: int = 32) -> list:
    """
    Per-sequence signal, preferring real data and predicting only what's
    actually missing.

    seqs         : list of sequence strings (e.g. ref or alt allele windows
                   around a variant).
    real_signals : list, same length as `seqs`. Each entry is one of:
                     - None                    no real signal at all for this
                                                sequence (an alt allele — it
                                                was never actually assayed).
                     - np.ndarray, some np.nan real signal exists but has
                                                gaps (e.g. an unmappable or
                                                blacklisted stretch sitting
                                                right on the variant). Use
                                                extract_bigwig_signal(...,
                                                fill_missing=False) to get
                                                arrays like this instead of
                                                the zero-filled default.
                     - np.ndarray, no np.nan   fully real, nothing to do.

    Only sequences that actually need a prediction go through the model —
    one batched forward pass covers all of them — so a sequence with
    complete real coverage never touches the network.

    Returns a list of np.ndarray, one per input sequence, in raw (linear)
    signal scale throughout: real values are passed through untouched,
    predicted values fill in only where real data was missing.
    """
    needs_pred = [i for i, s in enumerate(real_signals)
                  if s is None or np.isnan(s).any()]

    predicted = {}
    if needs_pred:
        pred_seqs = [seqs[i] for i in needs_pred]
        pred_out  = generate_signals(model, pred_seqs, max_len, device,
                                      batch_size, desc="Filling missing signal")
        predicted = dict(zip(needs_pred, pred_out))

    out = []
    for i, real in enumerate(real_signals):
        if real is None:
            # nothing real to fall back on -> pure model prediction
            out.append(predicted[i])
        elif np.isnan(real).any():
            # real signal exists but has gaps -> keep the real values,
            # fill only the missing (NaN) positions from the prediction
            filled = real.copy()
            gap    = np.isnan(filled)
            pred   = predicted[i]
            L      = min(len(filled), len(pred))
            filled[:L][gap[:L]] = pred[:L][gap[:L]]
            out.append(filled)
        else:
            # fully real already -> pass through, no model call needed
            out.append(real)

    return out


def get_variant_signal(seq: str,
                        real_signal: np.ndarray,
                        signal_ckpt: str,
                        device: torch.device = None) -> np.ndarray:
    """
    Convenience single-variant wrapper around fill_missing_signals.

    seq         : the variant-level sequence (ref or alt allele window).
    real_signal : real signal for `seq` if you have it (np.nan at any
                  missing/unmappable positions), or None if there's no
                  real signal at all for this sequence — the usual case
                  for an alt allele.
    signal_ckpt : path to a trained BPNet checkpoint (.pt).

    Loads the checkpoint fresh on every call — fine for one-off / notebook
    use. If you're scoring many variants, call load_bpnet(...) once and
    pass the model into fill_missing_signals(...) directly instead, so you
    aren't reloading the checkpoint per variant.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, max_len = load_bpnet(signal_ckpt, device)
    return fill_missing_signals([seq], [real_signal], model, max_len,
                                 device)[0]


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    p    = argparse.ArgumentParser(
        description="BPNet signal regression model: train + generate")
    subs = p.add_subparsers(dest="mode", required=True)

    # ── train ──────────────────────────────────────────────────────────────
    tr = subs.add_parser("train",
        help="Train BPNet on ref sequences + real BigWig signals")
    tr.add_argument("--input_tsv",    required=True,
                    help="TSV: chromosome/start/end/sequence columns")
    tr.add_argument("--bw_path",      required=True,
                    help="ReMap BigWig path (reMapDensity2022.bw)")
    tr.add_argument("--signal_ckpt",  required=True,
                    help="Output path for trained BPNet checkpoint (.pt)")
    tr.add_argument("--max_seq_len",  type=int,   default=1000)
    tr.add_argument("--n_filters",    type=int,   default=256)
    tr.add_argument("--n_res_layers", type=int,   default=8)
    tr.add_argument("--epochs",       type=int,   default=30)
    tr.add_argument("--batch_size",   type=int,   default=32)
    tr.add_argument("--lr",           type=float, default=1e-3)
    tr.add_argument("--peak_weight",  type=float, default=2.0,
                    help="How much extra weight positions with real signal "
                         "get in the loss: weight = 1 + peak_weight*sig "
                         "(sig is log1p-scale). 0 disables weighting "
                         "(equivalent to the old uniform MSE). Higher "
                         "values push harder on getting peaks right, at "
                         "some cost to background fit.")
    tr.add_argument("--grad_clip",    type=float, default=1.0,
                    help="Max gradient norm (torch.nn.utils.clip_grad_norm_). "
                         "Was hardcoded to 1.0 before peak_weight existed, "
                         "tuned for uniform (weight=1 everywhere) loss. A "
                         "high peak_weight can push a peak-containing "
                         "batch's raw gradient norm well past 1.0, in which "
                         "case this clip — not peak_weight — becomes the "
                         "binding constraint on how much peaks can actually "
                         "influence a training step. Raise this alongside "
                         "peak_weight if increasing peak_weight stops "
                         "visibly changing predictions.")
    tr.add_argument("--gpus",         type=str,   default=None,
                    help="Comma-separated physical GPU ids, e.g. '4,5,6,7'. "
                         "Restricts visibility to just these; if more than "
                         "one is given, training runs on all of them via "
                         "nn.DataParallel. Omit to use whatever's visible.")

    # ── generate ───────────────────────────────────────────────────────────
    ge = subs.add_parser("generate",
        help="Generate predicted signals for sequences (no BigWig needed)")
    ge.add_argument("--input_tsv",    required=True,
                    help="TSV with sequence column (ref OR alt alleles)")
    ge.add_argument("--signal_ckpt",  required=True,
                    help="Trained BPNet checkpoint (.pt)")
    ge.add_argument("--signals_out",  required=True,
                    help="Output .npy file for predicted signals")
    ge.add_argument("--batch_size",   type=int, default=32)
    ge.add_argument("--gpus",         type=str, default=None,
                    help="Comma-separated physical GPU ids, e.g. '4,5,6,7'. "
                         "Restricts which one(s) generate can see — "
                         "inference itself still runs on a single GPU, "
                         "no DataParallel here.")

    args = p.parse_args()

    # Must happen before any torch.cuda call (train_bpnet/run_generate are
    # the first to touch torch.cuda, so this is early enough either way).
    if args.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    if   args.mode == "train":     train_bpnet(args)
    elif args.mode == "generate":  run_generate(args)


if __name__ == "__main__":
    main()
