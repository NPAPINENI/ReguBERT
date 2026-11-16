import os
import json
import argparse
import random
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import pyBigWig
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

from transformers import (
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
    BertForMaskedLM,
    BertConfig,
    DataCollatorForLanguageModeling,
)



from transformers import TrainerCallback

class SaveExtrasCallback(TrainerCallback):
    def __init__(self, tokenizer, wrapper_kwargs: dict):
        self.tokenizer = tokenizer
        self.wrapper_kwargs = wrapper_kwargs

    def on_save(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:   # <-- add this
            return
        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        try:
            self.tokenizer.save_pretrained(ckpt_dir)
        except Exception as e:
            print(f"[warn] tokenizer.save_pretrained failed for {ckpt_dir}: {e}")
        try:
            with open(os.path.join(ckpt_dir, "cl_like_wrapper.json"), "w") as f:
                json.dump(self.wrapper_kwargs, f, indent=2)
        except Exception as e:
            print(f"[warn] writing cl_like_wrapper.json failed for {ckpt_dir}: {e}")

# =========================
# Utilities
# =========================

def _map_chrom_name(chrom: str, bw: pyBigWig.pyBigWig) -> str:
    chroms = bw.chroms()
    if chrom in chroms:
        return chrom
    if chrom.startswith("chr") and chrom[3:] in chroms:
        return chrom[3:]
    if not chrom.startswith("chr") and ("chr" + chrom) in chroms:
        return "chr" + chrom
    raise KeyError(f"Chromosome '{chrom}' not found in bigWig; have: {list(chroms.keys())[:8]} ...")


def extract_signal(chrom: str, start: int, end: int, bw: pyBigWig.pyBigWig, region_len: int) -> np.ndarray:
    chrom_mapped = _map_chrom_name(str(chrom), bw)
    chrom_len = bw.chroms()[chrom_mapped]

    s = max(0, int(start))
    e = min(int(end), chrom_len)
    if e <= s:
        return np.zeros(region_len, dtype=np.float32)

    vals = np.array(bw.values(chrom_mapped, s, e, numpy=True), dtype=np.float32)
    vals = np.nan_to_num(vals, nan=0.0)

    if len(vals) < region_len:
        vals = np.pad(vals, (0, region_len - len(vals)), mode="constant")
    elif len(vals) > region_len:
        vals = vals[:region_len]
    return vals


def pool_features_to_tokens(offsets: List[Tuple[int, int]], base_feat: np.ndarray) -> np.ndarray:
    """Used by the simple (non-chunked) dataset."""
    L = len(base_feat)
    out = []
    for (start, end) in offsets:
        if end <= start:
            out.append(0.0)
            continue
        s = max(0, min(L, start))
        e = max(0, min(L, end))
        out.append(float(base_feat[s:e].mean()) if e > s else 0.0)
    return np.array(out, dtype=np.float32)


# =========================
# Datasets
# =========================

class SeqFeatDataset(Dataset):
    """Simple dataset: tokenize full sequence, mean-pool per-base feature via offsets."""
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        tokenizer: AutoTokenizer,
        max_seq_len: int,
        signal_data: List[np.ndarray],
    ):
        assert len(rows) == len(signal_data), "rows and signal_data must have same length"
        self.rows = rows
        self.tok = tokenizer
        self.max_len = max_seq_len
        self.signal_data = signal_data

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        seq = str(r["sequence"]).upper().replace(" ", "")
        base_feat = self.signal_data[idx]

        enc = self.tok(
            seq,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
            return_special_tokens_mask=True,
            return_offsets_mapping=True,
        )

        offsets = enc["offset_mapping"][0].tolist()
        token_features = pool_features_to_tokens(offsets, base_feat)

        return {
            "input_ids": enc["input_ids"][0],
            "attention_mask": enc["attention_mask"][0],
            "special_tokens_mask": enc["special_tokens_mask"][0],
            "token_features": torch.tensor(token_features),
        }


class DNAPretrainDatasetWithPerBaseFeatures(Dataset):
    """
    Chunk each sequence into 'words' of length ≤ k (fixed or random).
    Tokenize with is_split_into_words; mean-pool per-base features to each token using offsets & word_ids.
    """
    def __init__(
        self,
        rows: List[Dict[str, Any]],
        tokenizer: AutoTokenizer,
        max_chars_per_token: int,
        signal_data: List[np.ndarray],
        chunking_mode: str = "fixed",      # "fixed" or "random"
        base_seed: Optional[int] = None,   # for reproducible random chunking
    ):
        assert len(rows) == len(signal_data), "rows and signal_data must have same length"
        self.rows = rows
        self.tok = tokenizer
        self.k = int(max_chars_per_token)
        if self.k <= 0:
            raise ValueError("--max_chars_per_token must be > 0")
        self.signal_data = signal_data
        self.chunking_mode = chunking_mode
        self.base_seed = 0 if base_seed is None else int(base_seed)

    def __len__(self):
        return len(self.rows)

    def _chunk_seq_fixed(self, s: str) -> List[str]:
        return [s[i:i+self.k] for i in range(0, len(s), self.k)]

    def _chunk_seq_random(self, s: str, idx: int) -> List[str]:
        rng = random.Random(self.base_seed ^ (idx * 0x9E3779B97F4A7C15))
        out, n = [], len(s)
        pos = 0
        while pos < n:
            max_take = min(self.k, n - pos)
            take = rng.randint(1, max_take)
            out.append(s[pos:pos+take])
            pos += take
        return out

    def _chunk_seq(self, s: str, idx: int) -> List[str]:
        if self.chunking_mode == "random":
            return self._chunk_seq_random(s, idx)
        return self._chunk_seq_fixed(s)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        seq = str(r["sequence"]).upper().replace(" ", "")
        base_feat = self.signal_data[idx]
        L = len(seq)

        # Ensure feature length matches sequence length
        if base_feat.shape[0] != L:
            if base_feat.shape[0] < L:
                pad_len = L - base_feat.shape[0]
                if base_feat.ndim == 1:
                    base_feat = np.pad(base_feat, (0, pad_len), mode="constant")
                else:
                    base_feat = np.pad(base_feat, ((0, pad_len), (0, 0)), mode="constant")
            else:
                base_feat = base_feat[:L, ...]

        chunks = self._chunk_seq(seq, idx)

        enc = self.tok(
            chunks,
            is_split_into_words=True,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=True,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            return_tensors="pt",
        )

        input_ids  = enc["input_ids"].squeeze(0)           # (T,)
        attn_mask  = enc["attention_mask"].squeeze(0)      # (T,)
        offsets    = enc["offset_mapping"].squeeze(0)      # (T, 2)
        word_ids   = enc.word_ids(batch_index=0)           # list len T
        spec_mask  = enc["special_tokens_mask"].squeeze(0) # (T,)

        # Precompute cumulative word starts (absolute index in original sequence)
        cum = [0]
        for w in chunks:
            cum.append(cum[-1] + len(w))

        tok_feats: List[np.ndarray] = []
        T = input_ids.size(0)
        for t in range(T):
            if attn_mask[t].item() == 0 or spec_mask[t].item() == 1 or word_ids[t] is None:
                if base_feat.ndim == 1:
                    tok_feats.append(np.array(0.0, dtype=np.float32))
                else:
                    tok_feats.append(np.zeros((base_feat.shape[1],), dtype=np.float32))
                continue

            start_in_word, end_in_word = map(int, offsets[t].tolist())
            if end_in_word <= start_in_word:
                if base_feat.ndim == 1:
                    tok_feats.append(np.array(0.0, dtype=np.float32))
                else:
                    tok_feats.append(np.zeros((base_feat.shape[1],), dtype=np.float32))
                continue

            wid = word_ids[t]
            abs_chunk_start = cum[wid]
            abs_s = max(0, min(L, abs_chunk_start + start_in_word))
            abs_e = max(0, min(L, abs_chunk_start + end_in_word))

            if abs_e <= abs_s:
                if base_feat.ndim == 1:
                    tok_feats.append(np.array(0.0, dtype=np.float32))
                else:
                    tok_feats.append(np.zeros((base_feat.shape[1],), dtype=np.float32))
            else:
                if base_feat.ndim == 1:
                    tok_feats.append(np.array(float(base_feat[abs_s:abs_e].mean()), dtype=np.float32))
                else:
                    tok_feats.append(base_feat[abs_s:abs_e].mean(axis=0).astype(np.float32))

        if (len(tok_feats) > 0) and (np.ndim(tok_feats[0]) == 0):
            token_features = torch.tensor(np.array(tok_feats, dtype=np.float32))  # (T,)
        else:
            token_features = torch.tensor(np.stack(tok_feats, axis=0).astype(np.float32))  # (T, D)

        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "special_tokens_mask": spec_mask,
            "token_features": token_features,
        }


# =========================
# Collator (MLM + MFM)
# =========================

class CL_LikeCollator:
    def __init__(
        self,
        tokenizer,
        mlm_probability=0.15,
        mfm_probability=0.15,
        feature_noise_std=0.0,
        tie_mfm_to_mlm=True,
        zero_features_when_masked=True,
        pad_to_multiple_of: Optional[int] = 8,  # can be useful for AMP kernels
    ):
        self.tokenizer = tokenizer
        self.mlm_probability = mlm_probability
        self.mfm_probability = mfm_probability
        self.feature_noise_std = feature_noise_std
        self.tie_mfm_to_mlm = tie_mfm_to_mlm
        self.zero_features_when_masked = zero_features_when_masked
        self.pad_to_multiple_of = pad_to_multiple_of

        self.mlm_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=self.mlm_probability,
        )

    def _pad_token_features(self, feats_list: List[torch.Tensor], max_len: int) -> torch.Tensor:
        """
        feats_list: list of (L,) or (L, D) tensors; pad with zeros to max_len along dim 0.
        returns: (B, max_len) or (B, max_len, D)
        """
        B = len(feats_list)
        first = feats_list[0]
        if first.dim() == 1:
            out = torch.zeros((B, max_len), dtype=torch.float32)
            for i, f in enumerate(feats_list):
                L = f.size(0)
                out[i, :L] = f
        else:
            D = first.size(1)
            out = torch.zeros((B, max_len, D), dtype=torch.float32)
            for i, f in enumerate(feats_list):
                L = f.size(0)
                out[i, :L, :] = f
        return out

    def __call__(self, features):
        # 1) Run the MLM collator (pads sequences)
        base_inputs = [{"input_ids": f["input_ids"],
                        "attention_mask": f["attention_mask"]} for f in features]
        batch = self.mlm_collator(base_inputs)  # adds 'labels'

        # 2) Padded length
        max_len = batch["input_ids"].size(1)

        # 3) Pad token_features to max_len and stack
        feats_list = [f["token_features"] for f in features]  # [(L,) or (L,D)]
        token_features = self._pad_token_features(feats_list, max_len)  # (B,L) or (B,L,D)

        # 4) Rebuild special_tokens_mask after padding
        with torch.no_grad():
            spec_masks = []
            for row_ids in batch["input_ids"]:
                ids_list = row_ids.tolist()
                spec = self.tokenizer.get_special_tokens_mask(ids_list, already_has_special_tokens=True)
                spec_masks.append(spec)
            special = torch.tensor(spec_masks, dtype=torch.bool, device=batch["input_ids"].device)  # (B,L)

        attn_mask = batch["attention_mask"].bool()     # (B,L)
        valid = attn_mask & (~special)                 # exclude pads & specials

        # 5) Build MFM mask
        if self.tie_mfm_to_mlm:
            mfm_mask = (batch["labels"] != -100) & valid
        else:
            B, L = valid.shape
            rand = torch.rand((B, L), dtype=torch.float32, device=valid.device)
            mfm_mask = (rand < self.mfm_probability) & valid

        # 6) Targets (clean)
        features_labels = token_features.clone()

        # 7) Optional noise
        if self.feature_noise_std > 0.0:
            token_features = token_features + torch.randn_like(token_features) * self.feature_noise_std

        # 8) Hide masked positions in inputs
        if self.zero_features_when_masked:
            if token_features.dim() == 3:
                token_features = token_features.masked_fill(mfm_mask.unsqueeze(-1), 0.0)
            else:
                token_features = token_features.masked_fill(mfm_mask, 0.0)

        # 9) Pack outputs
        batch["token_features"] = token_features
        batch["features_mask"] = mfm_mask.float()
        batch["features_labels"] = features_labels
        return batch


# =========================
# Model wrapper
# =========================

class CL_LikeForPretraining(nn.Module):
    """
    Wrapper around a BertForMaskedLM plus a small per-token regression head.
    """
    def __init__(
        self,
        base_mlm_ckpt: Optional[str] = None,
        bert_config: Optional[BertConfig] = None,
        feature_dim: int = 1,
        lambda_mlm: float = 1.0,
        lambda_mfm: float = 1.0
    ):
        super().__init__()
        if bert_config is not None:
            self.mlm = BertForMaskedLM(bert_config)
        else:
            assert base_mlm_ckpt is not None, "Provide either base_mlm_ckpt or bert_config"
            config = BertConfig.from_pretrained(base_mlm_ckpt)
            self.mlm = BertForMaskedLM.from_pretrained(base_mlm_ckpt, config=config)

        hidden = self.mlm.config.hidden_size
        self.feat_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, feature_dim),
        )
        self.lambda_mlm = float(lambda_mlm)
        self.lambda_mfm = float(lambda_mfm)
        self.feature_dim = int(feature_dim)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,                   # MLM labels from collator
        token_features=None,           # (B, L) inputs for MFM (noised)
        features_mask=None,            # (B, L) float/bool
        features_labels=None,          # (B, L) or (B, L, D)
        **kwargs,
    ):
        outputs = self.mlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        )
        total_loss = 0.0
        mlm_loss = outputs.loss
        if mlm_loss is not None:
            total_loss = total_loss + self.lambda_mlm * mlm_loss

        mfm_loss = None
        if (token_features is not None) and (features_mask is not None) and (features_labels is not None):
            last_hidden = outputs.hidden_states[-1]           # (B, L, H)
            pred_feat = self.feat_head(last_hidden)           # (B, L, D)
            if pred_feat.size(-1) == 1:
                pred_feat = pred_feat.squeeze(-1)             # (B, L)

            if pred_feat.dim() == 2:
                mask = (features_mask > 0).to(pred_feat.dtype)    # (B, L)
                num = torch.clamp(mask.sum(), min=1.0)
                mfm_loss = torch.sum(((pred_feat - features_labels) ** 2) * mask) / num
            else:
                mask = (features_mask > 0).to(pred_feat.dtype).unsqueeze(-1)  # (B, L, 1)
                num = torch.clamp(mask.sum(), min=1.0)
                mfm_loss = torch.sum(((pred_feat - features_labels) ** 2) * mask) / num

            total_loss = total_loss + self.lambda_mfm * mfm_loss

        return {
            "loss": total_loss,
            "mlm_loss": mlm_loss,
            "mfm_loss": mfm_loss,
            "logits": outputs.logits,
        }


class TrainerWithConfig(Trainer):
    """Also save the inner BERT config into each checkpoint dir."""
    def save_model(self, output_dir=None, _internal_call=False):
        super().save_model(output_dir, _internal_call=_internal_call)
        try:
            self.model.mlm.config.save_pretrained(output_dir)
        except Exception as e:
            print(f"[warn] could not save config.json to {output_dir}: {e}")


PretrainTrainer = TrainerWithConfig


# =========================
# Save/Load helpers
# =========================

def save_wrapper_config(output_dir: str, *, base_mlm_ckpt: str, feature_dim: int, lambda_mlm: float, lambda_mfm: float):
    wrapper = {
        "base_mlm_ckpt": base_mlm_ckpt,
        "feature_dim": int(feature_dim),
        "lambda_mlm": float(lambda_mlm),
        "lambda_mfm": float(lambda_mfm),
    }
    with open(os.path.join(output_dir, "cl_like_wrapper.json"), "w") as f:
        json.dump(wrapper, f, indent=2)


def load_trained_model(output_dir: str, map_location: Optional[str] = None) -> CL_LikeForPretraining:
    """
    Reload a previously saved pretraining wrapper:
      - reads wrapper params from cl_like_wrapper.json
      - reads inner MLM config from config.json in output_dir
      - loads pytorch_model.bin
    """
    if map_location is None:
        map_location = "cuda" if torch.cuda.is_available() else "cpu"

    with open(os.path.join(output_dir, "cl_like_wrapper.json"), "r") as f:
        wrap = json.load(f)

    bert_cfg = BertConfig.from_pretrained(output_dir)

    model = CL_LikeForPretraining(
        bert_config=bert_cfg,
        feature_dim=wrap.get("feature_dim", 1),
        lambda_mlm=wrap.get("lambda_mlm", 1.0),
        lambda_mfm=wrap.get("lambda_mfm", 1.0),
    )

    state_path = os.path.join(output_dir, "pytorch_model.bin")
    state_dict = torch.load(state_path, map_location=map_location)
    model.load_state_dict(state_dict, strict=True)
    return model


# =========================
# Argparse / Main
# =========================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_csv_path", type=str, required=True, help="Tab-delimited file with columns: chromosome,start,end,sequence[,Label]")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--remap_bw_path", type=str, required=True, help="BigWig file path for per-base signals")

    # Tokenization / length
    p.add_argument("--max_seq_len", type=int, default=1000, help="Used only by the simple (non-chunked) dataset")
    p.add_argument("--max_chars_per_token", type=int, default=30, help="Hard word boundary so a token cannot span >k chars.")

    # Collator behavior
    p.add_argument("--mlm_probability", type=float, default=0.15)
    p.add_argument("--mfm_probability", type=float, default=0.15)
    p.add_argument("--lambda_mlm", type=float, default=1.0)
    p.add_argument("--lambda_mfm", type=float, default=1.0)
    p.add_argument("--feature_noise_std", type=float, default=0.0)

    p.add_argument("--tie_mfm_to_mlm", dest="tie_mfm_to_mlm", action="store_true")
    p.add_argument("--no_tie_mfm_to_mlm", dest="tie_mfm_to_mlm", action="store_false")
    p.set_defaults(tie_mfm_to_mlm=True)

    p.add_argument("--zero_features_when_masked", dest="zero_features_when_masked", action="store_true")
    p.add_argument("--no_zero_features_when_masked", dest="zero_features_when_masked", action="store_false")
    p.set_defaults(zero_features_when_masked=True)

    # Trainer args
    p.add_argument("--per_device_train_batch_size", type=int, default=16)
    p.add_argument("--per_device_eval_batch_size", type=int, default=16)
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Load and normalize input
    df = pd.read_csv(args.input_csv_path, sep="\t")
    df = df.rename(columns={
        "chrom": "chromosome",   # flexible column names
        "Chromosome": "chromosome",
        "Start": "start",
        "End": "end",
        "Sequence": "sequence",
        "seq": "sequence",
    })
    
    df["sequence"] = df["sequence"].astype(str).str.upper()
    if "Label" not in df.columns:
        df["Label"] = 0

    # Train/dev split (80/20)
    train_df, dev_df = train_test_split(df, test_size=0.20, random_state=42, shuffle=True)
    train_df = train_df.reset_index(drop=True)
    dev_df   = dev_df.reset_index(drop=True)

    # BigWig signals
    def build_signals(rows_df: pd.DataFrame, bw_handle: pyBigWig.pyBigWig) -> List[np.ndarray]:
        sigs: List[np.ndarray] = []
        for _, row in rows_df.iterrows():
            chrom = str(row["chromosome"])
            start = int(row["start"])
            end   = int(row["end"])
            region_len = len(str(row["sequence"]))
            sig = extract_signal(chrom, start, end, bw=bw_handle, region_len=region_len)
            sigs.append(sig)
        return sigs

    with pyBigWig.open(args.remap_bw_path) as bw:
        train_signals = build_signals(train_df, bw)
        dev_signals   = build_signals(dev_df, bw) if len(dev_df) else []

    # Tokenizer (fast is required for offsets/word_ids)
    tokenizer = AutoTokenizer.from_pretrained(
        "zhihan1996/DNABERT-2-117M",
        trust_remote_code=True,
        use_fast=True,
    )
    # For the simple dataset you'd set: tokenizer.model_max_length = args.max_seq_len

    # Choose the chunked dataset (recommended; aligns with finetune style)
    train_rows = train_df.to_dict("records")
    dev_rows   = dev_df.to_dict("records")

    train_ds = DNAPretrainDatasetWithPerBaseFeatures(
        train_rows, tokenizer,
        max_chars_per_token=args.max_chars_per_token,
        signal_data=train_signals,
        chunking_mode="fixed",  # change to "random" if you want random boundaries per-sample
        base_seed=args.seed,
    )
    eval_ds  = DNAPretrainDatasetWithPerBaseFeatures(
        dev_rows, tokenizer,
        max_chars_per_token=args.max_chars_per_token,
        signal_data=dev_signals,
        chunking_mode="fixed",
        base_seed=args.seed,
    ) if len(dev_rows) else None

    # Collator / Model
    collator = CL_LikeCollator(
        tokenizer=tokenizer,
        mlm_probability=args.mlm_probability,
        mfm_probability=args.mfm_probability,
        feature_noise_std=args.feature_noise_std,
        tie_mfm_to_mlm=args.tie_mfm_to_mlm,
        zero_features_when_masked=args.zero_features_when_masked,
        pad_to_multiple_of=8,
    )

    model = CL_LikeForPretraining(
        base_mlm_ckpt="zhihan1996/DNABERT-2-117M",
        feature_dim=1,
        lambda_mlm=args.lambda_mlm,
        lambda_mfm=args.lambda_mfm,
    )

    # Prefer bf16 on Ampere+, otherwise fp16 if CUDA is available
    use_cuda = torch.cuda.is_available()
    bf16_ok = use_cuda and (torch.cuda.get_device_capability(0)[0] >= 8)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        logging_steps=10000,
        save_steps=10000,
        evaluation_strategy="steps" if eval_ds is not None else "no",
        eval_steps=5000 if eval_ds is not None else None,
        save_safetensors=False,
        save_total_limit=None,
        bf16=bf16_ok,
        fp16=(use_cuda and not bf16_ok),
        report_to=[],
        remove_unused_columns=False,  # keep extra tensors from the collator
    )

    # Some helpful run-time prints
    print("=== Sanity checks ===")
    print("Train sequences:", len(train_ds), "| Dev sequences:", len(eval_ds) if eval_ds is not None else 0)
    ex = train_ds[0]
    print("Example input_ids len:", int(ex["input_ids"].shape[0]),
          "| token_features len:", int(ex["token_features"].shape[0]))
    print("=====================")

    trainer = PretrainTrainer(
        model=model,
        args=training_args,
        data_collator=collator,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        compute_metrics=None,
    )
    wrapper_kwargs = {
        "base_mlm_ckpt": "zhihan1996/DNABERT-2-117M",
        "feature_dim": model.feature_dim,
        "lambda_mlm": args.lambda_mlm,
        "lambda_mfm": args.lambda_mfm,
    }
    trainer.add_callback(SaveExtrasCallback(tokenizer, wrapper_kwargs))

    trainer.train()

    # Save everything
    trainer.save_model(args.output_dir)          # weights + config via our Trainer subclass
    tokenizer.save_pretrained(args.output_dir)   # tokenizer files
    save_wrapper_config(
        args.output_dir,
        base_mlm_ckpt="zhihan1996/DNABERT-2-117M",
        feature_dim=model.feature_dim,
        lambda_mlm=args.lambda_mlm,
        lambda_mfm=args.lambda_mfm,
    )

    print(f"Saved to: {args.output_dir}")
    print("Files written:")
    for fn in ["pytorch_model.bin", "config.json", "cl_like_wrapper.json"]:
        print(" -", os.path.join(args.output_dir, fn))


if __name__ == "__main__":
    main()
