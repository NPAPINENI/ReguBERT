"""
Functions defined below are for identifying the ReMap signal at any
particular nucleotide.
"""


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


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


_BASE = {'A':0,'C':1,'G':2,'T':3,'a':0,'c':1,'g':2,'t':3}

def one_hot(seq: str, max_len: int = None) -> np.ndarray:
    """(4, L) float32.  Optionally pad/truncate to max_len."""
    L   = len(seq) if max_len is None else max_len
    ohe = np.zeros((4, L), dtype=np.float32)
    for i, b in enumerate(seq[:L]):
        if b in _BASE:
            ohe[_BASE[b], i] = 1.0
    return ohe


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
