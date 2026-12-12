"""Evasion detectors, baseline detectors and sanity checks on the adversarial samples of stages_packets.py.

No attack is run again: the saved samples (../<ds>/adv_samples/<run>_<attack>_{A,D}.csv) are loaded, and the data and
the split are rebuilt with the options of the attack run (../<ds>/adv_samples/<run>_options.json).

Models (all trained on the defender's training data D-train, tested on the attacker's test data and samples):
  rf                RF_BD, the botnet detector
  cascade_<ed>      RF_BD or an evasion detector, trained on the defender's adversarial samples (label bot) and the
                    benign D-test flows (label benign). <ed>: hsj, pgd, mimicry (one attack), all_but_hsj,
                    all_but_pgd, all_but_mimicry (the two other attacks), all (all three attacks)
  gbdt              gradient-boosted trees (scikit-learn HistGradientBoostingClassifier)
  gbdt_mono         the same with a monotonicity constraint: the bot score can only increase when a length or an IAT
                    increases. Since the attacker can only increase lengths and IATs, no attack can turn a detected
                    bot flow into a benign one.
  rf_sub            Random Forest on the same subsample as groot (reference for groot: separates the effect of the
                    subsample from that of the robust training)
  groot             GROOT robust Random Forest (Vos & Verwer, ICML 2021), trained against an attacker that may increase
                    every length by up to --groot-eps-len bytes and every IAT by up to --groot-eps-iat-ms (not iat_1
                    and not the directions)
  netbeacon         NetBeacon-style detector (feature design of Zhou et al., USENIX Security 2023): one Random Forest
                    per phase (after 1, 2, 4, 8, 16 packets) on the length, IAT and direction of the packet at the
                    phase and statistics of the packets so far (min/max/mean/variance/sum of the lengths and of the
                    IATs, packets and bytes per direction); a flow is classified by the model of the last phase it
                    reaches.

Test sets (attacker's test data):
  clean_bot        clean bot flows (recall)
  clean_benign     benign flows (FPR)
  <attack>         adversarial samples of the attack, all steps (recall)
  <attack>_changed only the samples that the attack changed (recall)
  shuffle_<attack> the same samples with the attack's changes moved to random manipulable positions of the same flow
                   (lengths to lengths, IATs to IATs; same number of changed values, added bytes and delay) (recall)
  jitter_<J>ms     benign flows, every IAT of packets 2..n increased by a random delay U(0, J ms) (FPR)
  pad_<B>B         benign flows, every forward packet increased by U{0..B} random bytes (FPR)

Outputs: ../<ds>/results/<run>_<suffix>.csv (model, test_set, metric, n, value), <run>_<suffix>_steps.csv (recall
per number of manipulated packets; step 0 = clean bot flows) and <run>_<suffix>.txt (log).

Usage (from this directory):
    python baselines.py --dataset cesnet                      # all models
    python baselines.py --dataset cesnet --models rf,cascade_all,gbdt_mono --suffix test
GROOT needs the package groot-trees (with NumPy 2, see README.md).
"""
import argparse
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from stages_packets import (ATTACKS, IAT_STEP, MAX_LEN, bounds_per_step, load_adv, load_options, postprocess, read_data,
                            rf, split)

EVASION_DETECTORS = {'hsj': ['hsj'], 'pgd': ['pgd'], 'mimicry': ['mimicry'],
                     **{f'all_but_{k}': [t for t in ATTACKS if t != k] for k in ATTACKS}, 'all': ATTACKS}
ALL_MODELS = ['rf', *(f'cascade_{e}' for e in EVASION_DETECTORS), 'gbdt', 'gbdt_mono', 'rf_sub', 'groot', 'netbeacon']
PHASES = [1, 2, 4, 8, 16]


# ------------------------------------------------------------------------------------------------- NetBeacon
def netbeacon_features(X, n, p):
    """Features of phase p (the first p packets, all real): the p-th packet and statistics of packets 1..p."""
    L, I, D = X[:, :p], X[:, n + 1:n + p], X[:, 2 * n:2 * n + p]
    stat = lambda v: [v.min(1), v.max(1), v.mean(1), v.var(1), v.sum(1)] if v.shape[1] else [np.zeros(len(X))] * 5
    fwd, bwd = D == 1, D == -1
    return np.column_stack([X[:, p - 1], X[:, n + p - 1], X[:, 2 * n + p - 1], *stat(L), *stat(I),
                            fwd.sum(1), bwd.sum(1), (L * fwd).sum(1), (L * bwd).sum(1)])


class NetBeacon:
    """One Random Forest per phase; a flow is classified by the model of the last phase that it reaches."""

    def __init__(self, opt):
        self.opt, self.n = opt, opt.num_packets

    def phase(self, nreal):
        return np.array([max(p for p in PHASES if p <= max(k, 1)) for k in nreal])

    def fit(self, X, y, nreal):
        self.models = {p: rf(self.opt).fit(netbeacon_features(X[nreal >= p], self.n, p), y[nreal >= p]) for p in PHASES}
        return self

    def predict(self, X, nreal):
        out = np.zeros(len(X), int)
        ph = self.phase(nreal)
        for p in PHASES:
            m = ph == p
            if m.any():
                out[m] = self.models[p].predict(netbeacon_features(X[m], self.n, p))
        return out


# ------------------------------------------------------------------------------------------------ sanity checks
def shuffle_changes(xa, x0, hi, ds, n, rs):
    """The changes of every sample, moved to random manipulable positions of the same kind (length / IAT) of the
    same flow; clipped to the bounds and rounded as by the attacks."""
    out = x0.copy()
    d = xa - x0
    for part in (slice(0, n), slice(n, 2 * n)):
        man = (hi - x0)[:, part] > 0
        dp = d[:, part]
        for r in np.flatnonzero(man.any(1)):
            idx = np.flatnonzero(man[r])
            out[r, part][idx] = x0[r, part][idx] + rs.permutation(dp[r, idx])
    return postprocess(out, x0, hi, ds, n, np.zeros(len(x0), bool))


def jitter_benign(Xb, nreal, ds, n, rs, ms=0, pad=0):
    """Benign flows with a random delay of up to `ms` milliseconds added to every IAT (packets 2..n), or 0..`pad`
    random bytes added to every forward packet."""
    x = Xb.copy()
    j = np.arange(n)
    if ms:
        real = (j >= 1) & (j < nreal[:, None])  # iat_2..iat_n of the real packets
        add = rs.uniform(0, ms * 1000, size=(len(x), n)) * real
        x[:, n:2 * n] = np.rint((x[:, n:2 * n] + add) / IAT_STEP[ds]) * IAT_STEP[ds]
    if pad:
        fwd = (x[:, 2 * n:] == 1) & (j < nreal[:, None])
        x[:, :n] = np.minimum(x[:, :n] + rs.integers(0, pad + 1, size=(len(x), n)) * fwd, np.maximum(x[:, :n], MAX_LEN[ds]))
    return x


# ----------------------------------------------------------------------------------------------------- models
def train_models(names, a, opt, X, y, nreal, iD_tr, iD_te, adv_D, log):
    n = opt.num_packets
    Xtr, ytr = X[iD_tr], y[iD_tr]
    M, t = {}, time.time()
    if 'rf' in names or any(m.startswith('cascade_') for m in names):
        M['rf'] = rf(opt).fit(Xtr, ytr)
        ben_D = iD_te[y[iD_te] == 0]
        for name, ts in EVASION_DETECTORS.items():
            if f'cascade_{name}' in names:
                xb = np.vstack([adv_D[k] for k in ts])
                M[f'ed_{name}'] = rf(opt).fit(np.vstack([xb, X[ben_D]]), np.r_[np.ones(len(xb), int), np.zeros(len(ben_D), int)])
        log(f'RF_BD and evasion detectors trained in {(time.time() - t) / 60:.1f} min')
    for name, cst in [('gbdt', None), ('gbdt_mono', [1] * (2 * n) + [0] * n)]:
        if name in names:
            t = time.time()
            M[name] = HistGradientBoostingClassifier(max_iter=a.gbdt_iter, monotonic_cst=cst, random_state=opt.seed).fit(Xtr, ytr)
            log(f'{name} trained in {(time.time() - t) / 60:.1f} min')
    if 'rf_sub' in names or 'groot' in names:
        rng = np.random.default_rng(opt.seed)
        ben, bot = iD_tr[y[iD_tr] == 0], iD_tr[y[iD_tr] == 1]
        sub = np.r_[rng.choice(ben, min(len(ben), a.groot_benign), replace=False), bot]
        log(f'subsample for rf_sub / groot: {min(len(ben), a.groot_benign)} benign, {len(bot)} bot flows of D-train')
        if 'rf_sub' in names:
            M['rf_sub'] = RandomForestClassifier(n_estimators=a.groot_trees, max_depth=a.groot_depth, n_jobs=-1,
                                                 random_state=opt.seed).fit(X[sub], y[sub])
        if 'groot' in names:
            from groot.model import GrootRandomForestClassifier
            # attack model of GROOT per feature: (0, eps) = may increase by up to eps; 0 = fixed (iat_1, directions)
            eps = [(0, a.groot_eps_len)] * n + [0] + [(0, a.groot_eps_iat_ms * 1000)] * (n - 1) + [0] * n
            t = time.time()
            M['groot'] = GrootRandomForestClassifier(attack_model=eps, n_estimators=a.groot_trees, max_depth=a.groot_depth,
                                                     random_state=opt.seed, n_jobs=-1).fit(X[sub], y[sub])
            log(f'groot trained in {(time.time() - t) / 60:.1f} min (eps: +{a.groot_eps_len} B, +{a.groot_eps_iat_ms} ms)')
    if 'netbeacon' in names:
        t = time.time()
        M['netbeacon'] = NetBeacon(opt).fit(Xtr, ytr, nreal[iD_tr])
        log(f'netbeacon trained in {(time.time() - t) / 60:.1f} min')
    return M


def predictor(name, M):
    """prediction function (samples, number of real packets) -> 0/1 of a model"""
    if name.startswith('cascade_'):
        ed = M['ed_' + name.split('_', 1)[1]]
        return lambda x, nr: M['rf'].predict(x) | ed.predict(x)
    if name == 'netbeacon':
        return lambda x, nr: M['netbeacon'].predict(x, nr)
    return lambda x, nr: np.asarray(M[name].predict(x)).astype(int)


# ------------------------------------------------------------------------------------------------------- main
def main(a):
    opt = load_options(a.dataset, a.run)
    ds, n = a.dataset, opt.num_packets
    os.makedirs(f'../{ds}/results', exist_ok=True)
    out = f'../{ds}/results/{a.run}_{a.suffix}'
    logf = open(out + '.txt', 'w')

    def log(s):
        print(s, flush=True)
        print(s, file=logf, flush=True)

    log(f'{datetime.now()}\n{vars(a)}')
    X, y, cat, nreal, csv_row, _, _ = read_data(ds, n, opt.sample_frac, opt.seed, opt.min_family, opt.max_benign)
    iA_tr, iA_te, iD_tr, iD_te = split(cat, opt.seed)
    adv_A = {k: load_adv(ds, a.run, k, 'A', csv_row, n) for k in ATTACKS}
    adv_D = {k: load_adv(ds, a.run, k, 'D', csv_row, n)[0] for k in ATTACKS}

    names = a.models.split(',')
    M = train_models(names, a, opt, X, y, nreal, iD_tr, iD_te, adv_D, log)

    # test sets: (name, samples, number of real packets, label, step or None)
    rs = np.random.default_rng(opt.seed + 7)
    botA, benA = iA_te[y[iA_te] == 1], iA_te[y[iA_te] == 0]
    sets = [('clean_bot', X[botA], nreal[botA], 1, None), ('clean_benign', X[benA], nreal[benA], 0, None)]
    for k, (xa, pos, st) in adv_A.items():
        sets.append((k, xa, nreal[pos], 1, st))
        ch = (xa != X[pos]).any(1)
        hi = bounds_per_step(X, pos[ch], st[ch], ds, n)
        sets.append((f'{k}_changed', xa[ch], nreal[pos[ch]], 1, st[ch]))
        sets.append((f'shuffle_{k}', shuffle_changes(xa[ch], X[pos[ch]], hi, ds, n, rs), nreal[pos[ch]], 1, st[ch]))
    for ms in a.jitter_ms:
        sets.append((f'jitter_{ms:g}ms', jitter_benign(X[benA], nreal[benA], ds, n, rs, ms=ms), nreal[benA], 0, None))
    for b in a.pad_bytes:
        sets.append((f'pad_{b}B', jitter_benign(X[benA], nreal[benA], ds, n, rs, pad=b), nreal[benA], 0, None))

    rows, steps = [], []
    for name in names:
        pred = predictor(name, M)
        for s, x, nr, lab, st in sets:
            p = pred(x, nr)
            rows.append({'model': name, 'test_set': s, 'metric': 'recall' if lab else 'fpr', 'n': len(x), 'value': p.mean()})
            if st is not None and s in ATTACKS:
                for k in np.unique(st):
                    steps.append({'model': name, 'attack': s, 'step': k, 'n': int((st == k).sum()), 'recall': p[st == k].mean()})
            if s == 'clean_bot':
                steps += [{'model': name, 'attack': k, 'step': 0, 'n': len(x), 'recall': p.mean()} for k in ATTACKS]
    res = pd.DataFrame(rows).round(6)
    res.to_csv(out + '.csv', index=False)
    pd.DataFrame(steps).round(6).to_csv(out + '_steps.csv', index=False)
    log('\n' + res.pivot_table(index='model', columns='test_set', values='value', sort=False).T.round(4).to_string())
    log(f'{datetime.now()} done')
    logf.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, choices=['cic', 'tii', 'cesnet'])
    p.add_argument('--run', help='name of the attack run of stages_packets.py (default <dataset>_attacks)')
    p.add_argument('--models', default=','.join(ALL_MODELS), help='comma-separated (default: all)')
    p.add_argument('--suffix', default='baselines', help='output: <run>_<suffix>.csv')
    p.add_argument('--gbdt-iter', type=int, default=200)
    p.add_argument('--groot-benign', type=int, default=50000, help='benign D-train flows of the rf_sub / groot subsample')
    p.add_argument('--groot-trees', type=int, default=100)
    p.add_argument('--groot-depth', type=int, default=None)
    p.add_argument('--groot-eps-len', type=float, default=50, help='GROOT: every length may grow by up to this many bytes')
    p.add_argument('--groot-eps-iat-ms', type=float, default=50, help='GROOT: every IAT may grow by up to this many ms')
    p.add_argument('--jitter-ms', type=lambda s: [float(v) for v in s.split(',')], default=[1, 10, 50])
    p.add_argument('--pad-bytes', type=lambda s: [int(v) for v in s.split(',')], default=[8])
    a = p.parse_args()
    a.run = a.run or f'{a.dataset}_attacks'
    main(a)
