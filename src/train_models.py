from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split

from scope_core import SimConfig, cached_matchings
ROOT = Path(__file__).resolve().parents[1]

from models import (
    EOS, PAD, SEP, TinyStructuredSLM, UserAttentionPlanner, FittedQPlanner,
    parameter_count,
)


class ScopeDataset(Dataset):
    def __init__(self, npz_path: Path):
        d = np.load(npz_path)
        self.prefixes = d['prefixes']
        self.targets = d['targets']
        self.user_feats = d['user_feats']
        self.prev_ids = d['prev_ids']
        self.labels = d['labels']
        self.q_values = d['q_values']
        self.cont_feats = d['cont_feats']

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        seq = np.concatenate([self.prefixes[i], self.targets[i]])
        return {
            'seq': torch.tensor(seq, dtype=torch.long),
            'prefix_len': torch.tensor(len(self.prefixes[i]), dtype=torch.long),
            'users': torch.tensor(self.user_feats[i], dtype=torch.float32),
            'prev_id': torch.tensor(self.prev_ids[i], dtype=torch.long),
            'label': torch.tensor(self.labels[i], dtype=torch.long),
            'q': torch.tensor(self.q_values[i], dtype=torch.float32),
            'cont': torch.tensor(self.cont_feats[i], dtype=torch.float32),
        }


def slm_loss(model, batch, device):
    # Teacher-forced autoregressive loss over the complete directed graph target:
    # one matching token, four SIC-orientation tokens, and EOS.
    seq = batch['seq'].to(device)
    prefix_len = int(batch['prefix_len'][0].item())
    targets = seq[:, prefix_len:]
    inp = seq[:, :-1]
    logits = model(inp)

    # Matching token is predicted from the final prefix position.
    match_logits = logits[:, prefix_len - 1, 160:160+105]
    loss_match = nn.functional.cross_entropy(match_logits, batch['label'].to(device))

    # Orientation tokens are predicted sequentially under teacher forcing.
    ori_losses = []
    for j in range(1, 5):
        pos = prefix_len - 1 + j
        pair_logits = logits[:, pos, torch.tensor([270, 271], device=device)]
        y = (targets[:, j] == 271).long()
        ori_losses.append(nn.functional.cross_entropy(pair_logits, y))

    # EOS is lightly weighted because structural correctness is determined by
    # the matching and the four orientation bits.
    eos_pos = prefix_len - 1 + 5
    loss_eos = nn.functional.cross_entropy(logits[:, eos_pos, :], targets[:, 5])
    return loss_match + 0.35 * torch.stack(ori_losses).mean() + 0.05 * loss_eos


@torch.no_grad()
def evaluate(model_slm, model_attn, model_q, loader, device):
    model_slm.eval(); model_attn.eval(); model_q.eval()
    slm_correct = attn_correct = q_correct = total = 0
    orientation_correct = orientation_total = 0
    slm_losses = []
    for batch in loader:
        slm_losses.append(float(slm_loss(model_slm, batch, device).item()))
        seq = batch['seq'].to(device)
        plen = int(batch['prefix_len'][0].item())
        # Prefix length is fixed in this dataset.
        logits = model_slm(seq[:, :plen])[:, -1, 160:160+105]
        pred = logits.argmax(dim=1)
        y = batch['label'].to(device)
        slm_correct += int((pred == y).sum().item())

        # Teacher-forced orientation accuracy on the four directed SIC bits.
        targets = seq[:, plen:]
        full_logits = model_slm(seq[:, :-1])
        for j in range(1, 5):
            pos = plen - 1 + j
            pair_logits = full_logits[:, pos, torch.tensor([270, 271], device=device)]
            ori_pred = pair_logits.argmax(dim=1)
            ori_y = (targets[:, j] == 271).long()
            orientation_correct += int((ori_pred == ori_y).sum().item())
            orientation_total += len(ori_y)

        attn_logits = model_attn(batch['users'].to(device), batch['prev_id'].to(device))
        attn_correct += int((attn_logits.argmax(dim=1) == y).sum().item())

        q_pred = model_q(batch['cont'].to(device))
        q_correct += int((q_pred.argmax(dim=1) == y).sum().item())
        total += len(y)
    return {
        'slm_loss': float(np.mean(slm_losses)),
        'slm_top1': slm_correct / total,
        'attn_top1': attn_correct / total,
        'q_top1': q_correct / total,
        'slm_orientation_accuracy': orientation_correct / max(1, orientation_total),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / 'data' / 'scope_dataset_ranked_v2.npz')
    ap.add_argument('--model-dir', type=Path, default=ROOT / 'models')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--seed', type=int, default=20260807)
    ap.add_argument('--slm-out', type=str, default='scope_slm.pt', help='SLM checkpoint filename')
    ap.add_argument('--slm-only', action='store_true', help='Train and save SLM only')
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = SimConfig(random_seed=args.seed)
    ds = ScopeDataset(args.data)
    n_val = max(1, int(0.15 * len(ds)))
    n_test = max(1, int(0.15 * len(ds)))
    n_train = len(ds) - n_val - n_test
    train_ds, val_ds, test_ds = random_split(ds, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(args.seed))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    slm = TinyStructuredSLM().to(device)
    attn = UserAttentionPlanner(cfg).to(device)
    qnet = FittedQPlanner(ds.cont_feats.shape[1], len(cached_matchings(cfg.users))).to(device)

    opt_slm = torch.optim.AdamW(slm.parameters(), lr=2e-3, weight_decay=1e-4)
    opt_attn = torch.optim.AdamW(attn.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_q = torch.optim.AdamW(qnet.parameters(), lr=8e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_slm, T_max=args.epochs)

    best_score = -1.0
    args.model_dir.mkdir(parents=True, exist_ok=True)
    history = []
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        slm.train(); attn.train(); qnet.train()
        losses = {'slm': [], 'attn': [], 'q': []}
        for batch in train_loader:
            opt_slm.zero_grad(set_to_none=True)
            loss_s = slm_loss(slm, batch, device)
            loss_s.backward()
            nn.utils.clip_grad_norm_(slm.parameters(), 1.0)
            opt_slm.step()
            losses['slm'].append(float(loss_s.item()))

            if args.slm_only:
                continue

            opt_attn.zero_grad(set_to_none=True)
            logits_a = attn(batch['users'].to(device), batch['prev_id'].to(device))
            loss_a = nn.functional.cross_entropy(logits_a, batch['label'].to(device))
            loss_a.backward(); opt_attn.step()

            opt_q.zero_grad(set_to_none=True)
            pred_q = qnet(batch['cont'].to(device))
            target_q = batch['q'].to(device)
            # Standardize each sample's action values. This keeps the fitted-Q scale stable.
            target_q = (target_q - target_q.mean(dim=1, keepdim=True)) / (target_q.std(dim=1, keepdim=True) + 1e-6)
            loss_q_value = nn.functional.smooth_l1_loss(pred_q, target_q)
            loss_q_rank = nn.functional.cross_entropy(pred_q, batch['label'].to(device))
            loss_q = loss_q_value + 0.35 * loss_q_rank
            loss_q.backward(); opt_q.step()

            losses['attn'].append(float(loss_a.item()))
            losses['q'].append(float(loss_q.item()))
        scheduler.step()
        metrics = evaluate(slm, attn, qnet, val_loader, device)
        row = {
            'epoch': epoch,
            **{f'train_{k}': (float(np.mean(v)) if v else float('nan')) for k, v in losses.items()},
            **metrics,
        }
        history.append(row)
        print(json.dumps(row))
        score = metrics['slm_top1'] if args.slm_only else (
            metrics['slm_top1'] + metrics['attn_top1'] + metrics['q_top1']
        )
        if score > best_score:
            best_score = score
            torch.save(slm.state_dict(), args.model_dir / args.slm_out)
            if not args.slm_only:
                torch.save(attn.state_dict(), args.model_dir / 'attn_sic.pt')
                torch.save(qnet.state_dict(), args.model_dir / 'fitted_q.pt')

    slm.load_state_dict(torch.load(args.model_dir / args.slm_out, map_location=device))
    if not args.slm_only:
        attn.load_state_dict(torch.load(args.model_dir / 'attn_sic.pt', map_location=device))
        qnet.load_state_dict(torch.load(args.model_dir / 'fitted_q.pt', map_location=device))
    test_metrics = evaluate(slm, attn, qnet, test_loader, device)
    meta = {
        'device': str(device),
        'elapsed_s': time.perf_counter() - start,
        'slm_parameters': parameter_count(slm),
        'attn_parameters': parameter_count(attn),
        'q_parameters': parameter_count(qnet),
        'train_samples': n_train, 'val_samples': n_val, 'test_samples': n_test,
        'test_metrics': test_metrics,
        'history': history,
    }
    (args.model_dir / 'training_metadata.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
