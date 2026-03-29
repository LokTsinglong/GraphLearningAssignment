#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal training example (instructor/TA use) for the released .npz graph format.

Features:
- Loads train/valid/test from <data_dir> (student_release or instructor_release).
- Shows ONE input example (shapes + a few values) at startup.
- Trains a small GNN regressor (GINEConv) with node/edge type embeddings.
- Reports VALID MAE/MSE each epoch.
- Saves the best checkpoint (by valid MAE).
- After training, loads the best checkpoint and exports TEST predictions to CSV
  in the required format: graph_id,pred (no header).

Requirements:
  pip install torch torch-geometric

Typical usage:
  # 1) Train and export test predictions (CSV)
  python minimal_train_gine.py --data_dir ./student_release --epochs 20 --batch_size 64 \
    --export_test_csv pred_test.csv

  # 2) Evaluate with the instructor script (needs hidden labels)
  python evaluate_predictions.py --data_dir ./instructor_release --pred_csv pred_test.csv

Export-only usage (skip training):
  python minimal_train_gine.py --data_dir ./student_release --export_only \
    --ckpt_path ./student_release/best_model.pt --export_test_csv pred_test.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


class NPZGraphDataset(torch.utils.data.Dataset):
    """Loads graphs stored as individual .npz files."""

    def __init__(self, split_dir: Path):
        self.split_dir = Path(split_dir)
        self.files = sorted(self.split_dir.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz files found in {self.split_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        f = self.files[idx]
        d = np.load(f, allow_pickle=False)

        node_type = torch.from_numpy(d["node_type"].astype(np.int64))    # (N,)
        edge_index = torch.from_numpy(d["edge_index"].astype(np.int64))  # (2, E)
        edge_type = torch.from_numpy(d["edge_type"].astype(np.int64))    # (E,)

        y = None
        if "y" in d.files:
            y = torch.from_numpy(d["y"].astype(np.float32)).view(-1)     # (1,)

        try:
            graph_id = int(Path(f).stem)  # 000123 -> 123
        except Exception:
            graph_id = idx

        data = Data(node_type=node_type, edge_index=edge_index, edge_type=edge_type, y=y)
        data.graph_id = graph_id
        return data


def show_one_input_example(dataset: NPZGraphDataset):
    g = dataset[0]
    print("\n=== One input example (first graph) ===")
    print(f"graph_id: {int(g.graph_id)}")
    print(f"num_nodes: {g.node_type.numel()}")
    print(f"num_edges: {g.edge_index.size(1)}")
    print(f"node_type dtype/shape: {g.node_type.dtype} {tuple(g.node_type.shape)}")
    print(f"edge_index dtype/shape: {g.edge_index.dtype} {tuple(g.edge_index.shape)}")
    print(f"edge_type dtype/shape: {g.edge_type.dtype} {tuple(g.edge_type.shape)}")
    print(f"node_type first 10: {g.node_type[:10].tolist()}")
    print(f"edge_index first 5 columns:\n{g.edge_index[:, :5]}")
    print(f"edge_type first 10: {g.edge_type[:10].tolist()}")
    if g.y is not None:
        print(f"y: {float(g.y.item()):.6f}")
    else:
        print("y: <missing in this split>")
    print("======================================\n")



@torch.no_grad()
def eval_loader(model, loader, device):
    model.eval()
    ys, preds = [], []
    for batch in loader:
        batch = batch.to(device)
        if batch.y is None:
            continue
        pred = model(batch)
        ys.append(batch.y.view(-1))
        preds.append(pred.view(-1))
    y = torch.cat(ys, dim=0)
    p = torch.cat(preds, dim=0)
    mae = torch.mean(torch.abs(y - p)).item()
    mse = torch.mean((y - p) ** 2).item()
    return mae, mse


@torch.no_grad()
def export_predictions_csv(model, loader, device, out_csv: Path):
    """Write predictions in required format: graph_id,pred (no header)."""
    model.eval()
    rows = []
    for batch in loader:
        batch = batch.to(device)
        pred = model(batch).detach().cpu().numpy().astype(np.float64)
        graph_ids = batch.graph_id.detach().cpu().numpy().astype(np.int64)
        for gid, pv in zip(graph_ids.tolist(), pred.tolist()):
            rows.append((int(gid), float(pv)))

    rows.sort(key=lambda x: x[0])

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8") as f:
        for gid, pv in rows:
            f.write(f"{gid},{pv}\n")

    print(f"Wrote predictions CSV: {out_csv} ({len(rows)} lines)")
    if rows:
        print("Preview (first 5 lines):")
        for gid, pv in rows[:5]:
            print(f"  {gid},{pv}")


def load_checkpoint_into(model: nn.Module, ckpt_path: Path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True, help="Path to student_release/ (or instructor_release/).")

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--hidden_dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])

    # export settings
    ap.add_argument("--export_test_csv", type=str, default="pred_test.csv",
                    help="Where to write TEST predictions CSV (graph_id,pred).")
    ap.add_argument("--export_valid_csv", type=str, default="",
                    help="(Optional) also export VALID predictions CSV.")
    ap.add_argument("--no_export", action="store_true",
                    help="If set, do not export predictions after training.")
    ap.add_argument("--export_only", action="store_true",
                    help="Skip training and only export predictions using --ckpt_path.")
    ap.add_argument("--ckpt_path", type=str, default="",
                    help="Checkpoint path to load for --export_only. Default: <out_dir>/best_model.pt")

    ap.add_argument("--out_dir", type=str, default="",
                    help="Where to save best_model.pt (and optionally outputs). Default: data_dir.")

    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    node_vocab = int(meta["node_type_vocab_size"])
    edge_vocab = int(meta["edge_type_vocab_size"])

    train_ds = NPZGraphDataset(data_dir / "train")
    valid_ds = NPZGraphDataset(data_dir / "valid")
    test_ds = NPZGraphDataset(data_dir / "test")

    show_one_input_example(train_ds)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

###################################################Bulid Your Model####################################################
    model = xxx
    opt = xxx
#######################################################################################################################

    best_path = Path(args.ckpt_path) if args.ckpt_path else (out_dir / "best_model.pt")

    # Export-only mode
    if args.export_only:
        if not best_path.exists():
            raise SystemExit(f"Checkpoint not found: {best_path}")
        load_checkpoint_into(model, best_path, device)
        print(f"Loaded checkpoint: {best_path}")
        if not args.no_export:
            export_predictions_csv(model, test_loader, device, Path(args.export_test_csv))
            if args.export_valid_csv:
                export_predictions_csv(model, valid_loader, device, Path(args.export_valid_csv))
        return

    # Train
    best_mae = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_graphs = 0

        for batch in train_loader:
            batch = batch.to(device)
            pred = model(batch)
            y = batch.y.view(-1)

            loss = F.l1_loss(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            bs = batch.num_graphs
            total_loss += loss.item() * bs
            total_graphs += bs

        train_l1 = total_loss / max(total_graphs, 1)
        val_mae, val_mse = eval_loader(model, valid_loader, device)

        print(f"Epoch {epoch:03d} | train_L1 {train_l1:.6f} | valid_MAE {val_mae:.6f} | valid_MSE {val_mse:.6f}")

        if val_mae < best_mae:
            best_mae = val_mae
            torch.save({"model": model.state_dict(), "meta": meta, "args": vars(args)}, best_path)
            print(f"  -> saved best model to {best_path} (best valid MAE={best_mae:.6f})")

    print(f"\nTraining done. Best valid MAE: {best_mae:.6f}")

    # Export predictions using the best checkpoint
    if not args.no_export:
        if not best_path.exists():
            raise SystemExit(f"Best checkpoint not found: {best_path}")
        load_checkpoint_into(model, best_path, device)
        print(f"Loaded best checkpoint for export: {best_path}")
        export_predictions_csv(model, test_loader, device, Path(args.export_test_csv))
        if args.export_valid_csv:
            export_predictions_csv(model, valid_loader, device, Path(args.export_valid_csv))


if __name__ == "__main__":
    main()
