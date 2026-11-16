#!/usr/bin/env python3
"""
Predict Pre-Existing Blanks, Save New Dataset
=============================================================
Takes an existing (Sequence, Label) file plus its row-aligned
(nucleotide_1..N) signal file, where some cells are ALREADY blank (NaN) —
e.g. from an upstream step that left the signal empty at variant
positions. For each row, finds whichever position(s) are already NaN,
uses the trained BPNet model to predict just those via
fill_missing_signals (real signal kept everywhere else), and writes out
a new matching pair of files with the blanks filled by the prediction.

This no longer introduces its own random blank — the previous version
picked one random position per row and blanked it itself. Now it only
fills whatever was already missing in the input, and a row can have
more than one blanked position (e.g. a multi-base variant), not just one.

Every row is processed, not a sample — for a smaller spot-check with a
full before/after comparison report instead, use
check_masked_predictions.py.

Usage
-----
python blank_and_predict.py \
    --sequence_label_tsv     /path/to/test.tsv \
    --signal_tsv             /path/to/sequence_test.tsv \
    --signal_ckpt            /data/projects/dna/DNABERT/examples/whole_genome_PT_with_BPNETMODEL/Peakweighted20_clip10_miss_bp_remap_predictor.pt \
    --new_sequence_label_tsv /path/to/new_test.tsv \
    --new_signal_tsv         /path/to/new_sequence_test.tsv

NOTE: on the cluster, Bpnet_signal_predictor.py is actually saved as
bp_net_missing.py in the BPNETMODEL directory. This script adds that
directory to sys.path so the import works no matter where it's run from.
"""
import argparse
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/data/projects/dna/DNABERT/examples/whole_genome_PT_with_BPNETMODEL")
from bp_net_missing import load_bpnet, fill_missing_signals


def blank_and_predict(sequence_label_tsv: str, signal_tsv: str,
                       signal_ckpt: str, new_sequence_label_tsv: str,
                       new_signal_tsv: str, seed: int = None,
                       batch_size: int = 32) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seq_df = pd.read_csv(sequence_label_tsv, sep="\t")
    sig_df = pd.read_csv(signal_tsv, sep="\t")
    if len(seq_df) != len(sig_df):
        raise ValueError(f"Row count mismatch: {sequence_label_tsv} has "
                          f"{len(seq_df)} rows, {signal_tsv} has "
                          f"{len(sig_df)} — they need to be row-aligned")
    if "Sequence" not in seq_df.columns:
        raise ValueError(f"No `Sequence` column in {sequence_label_tsv}. "
                          f"Available: {list(seq_df.columns)}")
    nuc_cols = [c for c in sig_df.columns if c.startswith("nucleotide_")]
    if not nuc_cols:
        raise ValueError(f"No nucleotide_N columns found in {signal_tsv}")

    n_rows = len(seq_df)
    print(f"Processing all {n_rows} rows from {sequence_label_tsv} — "
          f"predicting whatever position(s) are already blank per row "
          f"(no new blanking introduced)")

    seqs, gapped_signals, blank_positions_list = [], [], []
    n_rows_no_blank = 0
    total_blanks_found = 0
    for idx in range(n_rows):
        seq = str(seq_df.iloc[idx]["Sequence"]).upper()
        real = sig_df.iloc[idx][nuc_cols].to_numpy(dtype=np.float32)
        L = min(len(seq), len(real))
        seq, real = seq[:L], real[:L]

        positions = np.where(np.isnan(real))[0].tolist()
        if not positions:
            n_rows_no_blank += 1
        total_blanks_found += len(positions)

        seqs.append(seq)
        gapped_signals.append(real)  # already has the NaN(s) — nothing to blank here
        blank_positions_list.append(positions)

    print(f"Found {total_blanks_found} blanked position(s) across {n_rows} rows "
          f"({n_rows_no_blank} row(s) had none — left untouched)")

    model, max_len = load_bpnet(signal_ckpt, device)
    print(f"Loaded BPNet from {signal_ckpt}  (max_len={max_len})")

    # fill_missing_signals is expected to predict wherever gapped_signals is
    # NaN — verified for exactly one NaN per row previously; if a row here
    # has more than one (common for multi-base variants), double check the
    # filled output actually covers all of them, not just the first.
    filled = fill_missing_signals(seqs, gapped_signals, model, max_len,
                                   device, batch_size)

    # ---- new signal file: real everywhere, prediction at each position
    #      that was already blank in this row -----------------------------
    new_sig_df = sig_df.copy()
    n_filled_cells = 0
    for idx, (filled_row, positions) in enumerate(zip(filled, blank_positions_list)):
        for pos in positions:
            col = nuc_cols[pos]
            new_sig_df.loc[idx, col] = filled_row[pos]
            n_filled_cells += 1

    new_sig_df.to_csv(new_signal_tsv, sep="\t", index=False)
    print(f"Filled {n_filled_cells} cell(s). Saved new signal file → {new_signal_tsv}")

    # Sequence/Label don't change — written out anyway so you have a
    # clean, unambiguous matching pair rather than reusing the old file.
    seq_df.to_csv(new_sequence_label_tsv, sep="\t", index=False)
    print(f"Saved matching sequence/label file (unchanged) → {new_sequence_label_tsv}")

    still_missing = int(new_sig_df[nuc_cols].isna().sum().sum())
    print(f"Sanity check: {still_missing} cell(s) still empty in the new "
          f"signal file (should be 0)")

    return new_sig_df


def main():
    p = argparse.ArgumentParser(
        description="Predict whatever position(s) are already blank per "
                    "row with BPNet, and save a new filled dataset")
    p.add_argument("--sequence_label_tsv", required=True,
                   help="TSV with a Sequence column (e.g. test.tsv)")
    p.add_argument("--signal_tsv",         required=True,
                   help="Row-aligned TSV with nucleotide_1..N signal "
                        "columns, some already NaN (e.g. sequence_test.tsv)")
    p.add_argument("--signal_ckpt",        required=True,
                   help="Trained BPNet checkpoint (.pt)")
    p.add_argument("--new_sequence_label_tsv", required=True,
                   help="Output path for the new Sequence/Label TSV")
    p.add_argument("--new_signal_tsv",     required=True,
                   help="Output path for the new signal TSV, blanks filled")
    p.add_argument("--seed",               type=int, default=None,
                   help="Unused now that blanking is no longer random — "
                        "kept so existing commands with --seed don't break")
    p.add_argument("--batch_size",         type=int, default=32)
    args = p.parse_args()
    blank_and_predict(args.sequence_label_tsv, args.signal_tsv,
                       args.signal_ckpt, args.new_sequence_label_tsv,
                       args.new_signal_tsv, args.seed, args.batch_size)


if __name__ == "__main__":
    main()