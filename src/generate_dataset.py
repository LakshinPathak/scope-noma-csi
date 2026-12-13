from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from csi import apply_csi_error
from scope_core import SimConfig, cached_matchings, evaluate_matching, pair_table, sample_static_state
from models import encode_prefix, encode_target, continuous_features

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=int, default=3000)
    ap.add_argument('--output', type=Path, default=ROOT / 'data' / 'scope_dataset_ranked_v2.npz')
    ap.add_argument('--seed', type=int, default=20260807)
    ap.add_argument('--csi-error', type=float, default=0.1, help='Planner CSI error std (dB)')
    ap.add_argument('--csi-staleness', type=int, default=0, help='CSI delay slots (static data uses error only)')
    args = ap.parse_args()

    cfg = SimConfig(
        random_seed=args.seed,
        csi_error_std_db=float(args.csi_error),
        csi_staleness_slots=int(args.csi_staleness),
    )
    rng = np.random.default_rng(args.seed)
    matchings = cached_matchings(cfg.users)
    prefixes, targets, user_feats, prev_ids, labels, q_values, cont_feats = [], [], [], [], [], [], []

    for s in range(args.samples):
        channels_true, r_min, e_min = sample_static_state(rng, cfg)
        channels_planner = apply_csi_error(channels_true, rng, cfg)
        # Canonicalize by estimated (planner) channel gains; labels use the true PHY oracle.
        order = np.argsort(channels_planner)
        channels_planner = channels_planner[order]
        r_min, e_min = r_min[order], e_min[order]
        channels = channels_true[order]
        prev_id = -1
        prev_match = None
        ptab = pair_table(channels, r_min, e_min, cfg)
        sols = [evaluate_matching(mid, channels, r_min, e_min, cfg, prev_match, precomputed=ptab) for mid in range(len(matchings))]
        values = np.asarray([x.utility for x in sols], dtype=np.float32)
        label = int(np.argmax(values))
        target_sol = sols[label]

        prefixes.append(np.asarray(encode_prefix(channels_planner, r_min, e_min, prev_id, cfg), dtype=np.int64))
        targets.append(np.asarray(encode_target(label, target_sol.orientations), dtype=np.int64))
        # User attention features: normalized log channel, rate target, energy target.
        users = np.stack([
            np.clip((np.log(np.maximum(channels_planner, 1e-6)) + 4.0) / 8.0, 0.0, 1.0),
            (r_min - 0.35) / 0.45,
            (e_min - 0.08) / 0.12,
        ], axis=1).astype(np.float32)
        user_feats.append(users)
        prev_ids.append(prev_id + 1)  # zero encodes no previous graph
        labels.append(label)
        q_values.append(values)
        cont_feats.append(continuous_features(channels_planner, r_min, e_min, prev_id, cfg))

        if (s + 1) % 1000 == 0:
            print(f'generated {s+1}/{args.samples}')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        prefixes=np.stack(prefixes), targets=np.stack(targets),
        user_feats=np.stack(user_feats), prev_ids=np.asarray(prev_ids, dtype=np.int64),
        labels=np.asarray(labels, dtype=np.int64), q_values=np.stack(q_values),
        cont_feats=np.stack(cont_feats),
    )
    print(args.output)


if __name__ == '__main__':
    main()
