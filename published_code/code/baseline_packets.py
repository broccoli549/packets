"""Detection of clean (unmanipulated) bot flows after the first k packets (k = 1..20), for four feature sets.

The data and the split are the same as in stages_packets.py (default options: families with at least 100 flows, at
most 1,000,000 benign flows, seed 42, 50/50 attacker/defender, each 80/20 train/test). For every k and feature set,
a Random Forest (100 trees) is trained on the defender's training data with the features of the first k packets only,
and evaluated on the attacker's test data (the clean flows that are manipulated in the attack experiments). Flows
with fewer than k packets keep their zero padding. With all features and k = 20, the model is the botnet detector
RF_BD of stages_packets.py.

Feature sets: length (len_1..k), IAT (iat_1..k; iat_1 is always 0, so IAT with k = 1 only predicts the majority
class), length + IAT, length + IAT + direction (dir_1..k).
Output per dataset: ../<dataset>/results/baseline.csv with the recall (bot flows) and the false-positive rate (benign
flows) per feature set and k.

Usage (from this directory): python baseline_packets.py cic tii cesnet
"""
import argparse
import os
import time

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from stages_packets import read_data, split

N = 20
SEED, MIN_FAMILY, MAX_BENIGN, TREES = 42, 100, 1_000_000, 100
FEATURE_SETS = {'len': ('len',), 'iat': ('iat',), 'len+iat': ('len', 'iat'), 'len+iat+dir': ('len', 'iat', 'dir')}


def columns(groups, k):
    """column indices of the first k packets of the feature groups (order of stages_packets.feature_names)"""
    offset = {'len': 0, 'iat': N, 'dir': 2 * N}
    return [offset[g] + j for g in groups for j in range(k)]


def run(ds):
    X, y, cat, _, _, _, _ = read_data(ds, N, 1.0, SEED, MIN_FAMILY, MAX_BENIGN)
    _, iA_te, iD_tr, _ = split(cat, SEED)
    bot, ben = iA_te[y[iA_te] == 1], iA_te[y[iA_te] == 0]
    print(f'{ds}: training data (D) {len(iD_tr)} flows, test data (A) {len(bot)} bot / {len(ben)} benign', flush=True)
    rows = []
    for name, groups in FEATURE_SETS.items():
        for k in range(1, N + 1):
            t = time.time()
            c = columns(groups, k)
            model = RandomForestClassifier(n_estimators=TREES, n_jobs=-1, random_state=SEED).fit(X[iD_tr][:, c], y[iD_tr])
            recall = model.predict(X[bot][:, c]).mean()
            fpr = model.predict(X[ben][:, c]).mean()
            rows.append({'dataset': ds, 'features': name, 'packets': k, 'recall': recall, 'fpr': fpr,
                         'n_bot': len(bot), 'n_benign': len(ben)})
            print(f'  {name:12s} k={k:2d} recall {recall:.3f} fpr {fpr:.5f} ({time.time() - t:.0f} s)', flush=True)
    pd.DataFrame(rows).to_csv(f'../{ds}/results/baseline.csv', index=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('datasets', nargs='+', choices=['cic', 'tii', 'cesnet'])
    for ds in p.parse_args().datasets:
        os.makedirs(f'../{ds}/results', exist_ok=True)
        run(ds)
