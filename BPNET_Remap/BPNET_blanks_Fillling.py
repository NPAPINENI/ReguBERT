
"""
Fill pre-existing blank (NaN) signal positions with BPNet predictions
=====================================================================
Takes a (Sequence, Label) TSV and its row-aligned signal TSV
(nucleotide_1..N columns, some cells already NaN). Every blank cell is
predicted with the trained BPNet model; real signal is kept everywhere else.
Writes a new matching pair of files.

Usage
-----
python BPNET_blanks_Fillling.py \\
    --sequence_label_tsv     /path/to/test.tsv \\
    --signal_tsv             /path/to/sequence_test.tsv \\
    --signal_ckpt            /path/to/pretrained_model.pt \\
    --new_sequence_label_tsv /path/to/new_test.tsv \\
    --new_signal_tsv         /path/to/new_sequence_test.tsv

Pretrained model (download the .pt file):
https://drive.google.com/file/d/1H588-B-aCaedEehoWoqdFv-FepmqzVDM/view?usp=drive_link

Requires bp_net_missing.py (load_bpnet, fill_missing_signals) in the same
folder as this script, or pass --bpnet_dir /path/to/that/folder.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sequence_label_tsv", required=True, help="TSV with a Sequence column")
    p.add_argument("--signal_tsv", required=True,
                   help="Row-aligned TSV with nucleotide_1..N columns (some NaN)")
    p.add_argument("--signal_ckpt", required=True, help="Pretrained BPNet checkpoint (.pt)")
    p.add_argument("--new_sequence_label_tsv", required=True, help="Output Sequence/Label TSV")
    p.add_argument("--new_signal_tsv", required=True, help="Output signal TSV, blanks filled")
    p.add_argument("--bpnet_dir", default=str(Path(__file__).resolve().parent),
                   help="Folder containing bp_net_missing.py (default: this script's folder)")
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    sys.path.insert(0, args.bpnet_dir)
    from bp_net_missing import load_bpnet, fill_missing_signals

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seq_df = pd.read_csv(args.sequence_label_tsv, sep="\t")
    sig_df = pd.read_csv(args.signal_tsv, sep="\t")
    if len(seq_df) != len(sig_df):
        sys.exit(f"Row count mismatch: {len(seq_df)} vs {len(sig_df)} (must be row-aligned)")
    if "Sequence" not in seq_df.columns:
        sys.exit(f"No `Sequence` column. Found: {list(seq_df.columns)}")
    nuc_cols = [c for c in sig_df.columns if c.startswith("nucleotide_")]
    if not nuc_cols:
        sys.exit("No nucleotide_N columns found in the signal file")

    seqs, signals, blanks = [], [], []
    for i in range(len(seq_df)):
        seq = str(seq_df.iloc[i]["Sequence"]).upper()
        real = sig_df.iloc[i][nuc_cols].to_numpy(dtype=np.float32)
        n = min(len(seq), len(real))
        seqs.append(seq[:n])
        signals.append(real[:n])
        blanks.append(np.where(np.isnan(real[:n]))[0].tolist())
    print(f"{len(seq_df)} rows, {sum(map(len, blanks))} blank position(s) to fill")

    model, max_len = load_bpnet(args.signal_ckpt, device)
    filled = fill_missing_signals(seqs, signals, model, max_len, device, args.batch_size)

    new_sig = sig_df.copy()
    for i, (row, positions) in enumerate(zip(filled, blanks)):
        for pos in positions:
            new_sig.loc[i, nuc_cols[pos]] = row[pos]

    new_sig.to_csv(args.new_signal_tsv, sep="\t", index=False)
    seq_df.to_csv(args.new_sequence_label_tsv, sep="\t", index=False)
    left = int(new_sig[nuc_cols].isna().sum().sum())
    print(f"Saved {args.new_signal_tsv} and {args.new_sequence_label_tsv}")
    print(f"Cells still empty: {left} (should be 0)")


if __name__ == "__main__":
    main()
