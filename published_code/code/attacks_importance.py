"""Permutation importance of the feature groups (all lengths, all IATs, all directions) of the botnet detector and the
evasion detectors, on clean flows and on the adversarial samples of every attack.

For every dataset, the data and the split of the attack run are rebuilt (../<ds>/adv_samples/<run>_options.json).
RF_BD is trained on D-train, one evasion detector per attack and one for all three attacks on the defender's
adversarial samples (+ the benign D-test flows, as in baselines.py). The importance of a group is the drop in balanced
accuracy when the values of all features of the group are permuted across the samples (--repeats repetitions), on
  clean: a random subsample of the benign A-test flows (--perm-benign flows) + the clean bot A-test flows
  adv:   the same benign subsample + all adversarial samples of the attacker for this attack

Output: ../<ds>/results/<run>_importance_groups.csv with the columns
  attack, model (rf_bd = botnet detector, ed = evasion detector trained on this attack, ed_all = evasion detector
  trained on all three attacks), set (clean / adv), group (len_* / iat_* / dir_*), mean, std

Usage (from this directory): python attacks_importance.py cic tii cesnet
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from stages_packets import ATTACKS, load_adv, load_options, read_data, rf, split

GROUPS = ['len_*', 'iat_*', 'dir_*']


def group_importance(model, X, y, n, repeats, seed):
    """mean and standard deviation of the drop in balanced accuracy per feature group"""
    rng = np.random.default_rng(seed)
    base = balanced_accuracy_score(y, model.predict(X))
    out = []
    for g in range(3):
        cs = list(range(g * n, (g + 1) * n))
        Xp, drop = X.copy(), []
        for _ in range(repeats):
            Xp[:, cs] = X[np.ix_(rng.permutation(len(X)), cs)]
            drop.append(base - balanced_accuracy_score(y, model.predict(Xp)))
        out.append((np.mean(drop), np.std(drop)))
    return out


def main(ds, a):
    run = a.run or f'{ds}_attacks'
    opt = load_options(ds, run)
    n = opt.num_packets
    t = time.time()
    X, y, cat, nreal, csv_row, _, _ = read_data(ds, n, opt.sample_frac, opt.seed, opt.min_family, opt.max_benign)
    iA_tr, iA_te, iD_tr, iD_te = split(cat, opt.seed)
    RF_BD = rf(opt).fit(X[iD_tr], y[iD_tr])
    ben_D = iD_te[y[iD_te] == 0]
    train_ed = lambda xb: rf(opt).fit(np.vstack([xb, X[ben_D]]), np.r_[np.ones(len(xb), int), np.zeros(len(ben_D), int)])
    rng = np.random.default_rng(opt.seed)
    ben = iA_te[y[iA_te] == 0]
    ben = rng.choice(ben, min(a.perm_benign, len(ben)), replace=False)
    bot = iA_te[y[iA_te] == 1]
    clean = (np.vstack([X[ben], X[bot]]), np.r_[np.zeros(len(ben), int), np.ones(len(bot), int)])
    adv_A = {k: load_adv(ds, run, k, 'A', csv_row, n)[0] for k in ATTACKS}
    adv_D = {k: load_adv(ds, run, k, 'D', csv_row, n)[0] for k in ATTACKS}

    rows = []

    def add(attack, name, model, sets):
        for s, (Xs, ys) in sets:
            for g, (mean, std) in zip(GROUPS, group_importance(model, Xs, ys, n, a.repeats, opt.seed)):
                rows.append({'attack': attack, 'model': name, 'set': s, 'group': g, 'mean': round(mean, 5), 'std': round(std, 5)})

    advsets = {k: (np.vstack([X[ben], adv_A[k]]), np.r_[np.zeros(len(ben), int), np.ones(len(adv_A[k]), int)]) for k in ATTACKS}
    for k in ATTACKS:
        ED = train_ed(adv_D[k])
        for name, model in [('rf_bd', RF_BD), ('ed', ED)]:
            add(k, name, model, [('clean', clean), ('adv', advsets[k])])
        print(f'{ds} {k}: done ({time.time() - t:.0f} s)', flush=True)
    # evasion detector trained on all three attacks (one model, tested on the samples of every attack)
    ED = train_ed(np.vstack([adv_D[k] for k in ATTACKS]))
    for k in ATTACKS:
        add(k, 'ed_all', ED, [('clean', clean), ('adv', advsets[k])])
    print(f'{ds} ed_all: done ({time.time() - t:.0f} s)', flush=True)
    res = pd.DataFrame(rows)
    os.makedirs(f'../{ds}/results', exist_ok=True)
    res.to_csv(f'../{ds}/results/{run}_importance_groups.csv', index=False)
    print(res.pivot_table(index=['model', 'group'], columns=['attack', 'set'], values='mean', sort=False).round(3).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('datasets', nargs='+', choices=['cic', 'tii', 'cesnet'])
    p.add_argument('--run', help='name of the attack run of stages_packets.py (default <dataset>_attacks)')
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--perm-benign', type=int, default=20000)
    a = p.parse_args()
    for ds in a.datasets:
        main(ds, a)
