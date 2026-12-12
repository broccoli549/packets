"""Adversarial attacks on a packet-based botnet detector and evasion detectors as a defense. One run = one dataset.

Input: ../<dataset>/dataset/<dataset>_packets.csv (built by make_packet_csvs.py) with the features len_1..20,
iat_1..20 and dir_1..20 of the first 20 packets of every flow.

Experiment
    1. Data: bot families with fewer than --min-family (100) flows are dropped, and at most --max-benign (1,000,000)
       benign flows are kept (seeded random sample). The flows are split 50/50 into attacker (A) and defender (D)
       data, stratified by family (benign is its own class), and each half 80/20 into training and test data.
    2. Models: the attacker trains its substitute RF_A on A-train, the defender its botnet detector RF_BD on D-train
       (Random Forests with --trees trees).
    3. Attacks: for every bot flow of the test data and every step i = 1..20, the forward packets (dir = +1, sent by
       the bot, which starts the flow) among the first i packets are manipulated. Only flows with at least i real
       packets are attacked at step i, so the zero padding never changes. The bot check (upper_bounds, postprocess):
       lengths may only increase (up to MAX_LEN) and IATs may only increase (up to the idle timeout; iat_1 stays 0),
       directions never change, all values are rounded to the resolution of the dataset, and the sum of the IATs
       stays below the active timeout. Three attacks, targeted to the class benign:
         hsj      HopSkipJump (decision-based) against RF_A
         pgd      projected gradient descent against a differentiable substitute, an MLP trained on A-train
         mimicry  copies the lengths and IATs of benign training flows (traffic morphing), checked against RF_A
       The attacker's samples (A) are generated from A-test against the attacker's models, the defender's samples (D)
       from D-test against the defender's own models (RF_BD, and an MLP trained on D-train for PGD).
    4. Defense: evasion detectors (Random Forests) are trained on the defender's samples of one attack, of each pair
       of attacks and of all three attacks (label bot) and on the benign D-test flows (label benign). Each forms a
       cascade with RF_BD (a flow is bot if either model says bot) and is tested on the attacker's samples of every
       attack. The attacker's samples are never used for training and are transferred without any query to the
       defender's models.

Outputs
    ../<dataset>/adv_samples/<name>_<attack>_{A,D}.csv   adversarial samples: row = row index in the dataset CSV,
                                                         step = number of manipulated packets, start = result code of
                                                         the attack (START), rounded_up, and the 60 features
    ../<dataset>/adv_samples/<name>_options.json         options of the run (read by baselines.py and
                                                         attacks_importance.py to rebuild the same split)
    ../<dataset>/results/<name>.txt                      log
    ../<dataset>/results/<name>_ed.csv / _ed_steps.csv   recall and FPR of RF_A, RF_BD, the evasion detectors and the
                                                         cascades (all steps pooled / per step)

Usage (from this directory)
    python stages_packets.py --dataset tii --name tii_attacks
    python stages_packets.py --dataset cesnet --name cesnet_attacks --workers 32
    # reuse the HSJ samples of an earlier run with the same options (HSJ is by far the slowest attack)
    python stages_packets.py --dataset cesnet --name cesnet_attacks2 --reuse-hsj cesnet_attacks
"""
import argparse
import json
import logging
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from art.attacks.evasion import HopSkipJump
from art.estimators.classification import BlackBoxClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

IDLE_US, ACTIVE_US = 5_000_000, 60_000_000           # flow timeouts used to build the dataset CSVs (microseconds)
MAX_LEN = {'cic': 1500, 'tii': 1500, 'cesnet': 1460}  # maximum length: IP total length (MTU) / CESNET payload length
IAT_STEP = {'cic': 1, 'tii': 1, 'cesnet': 1000}       # IAT resolution in microseconds (CESNET timestamps: 1 ms)
ATTACKS = ['hsj', 'pgd', 'mimicry']
# result codes of the attacks ('start' column of the adversarial samples)
# (1: HSJ started from a benign training flow, 2: HSJ started from random values; PGD and mimicry use 0, 1 and 3)
START = {0: 'not attacked (already benign)', 1: 'found', 2: 'found (random start)', 3: 'none found (unchanged)',
         4: 'HSJ aborted (unchanged)'}
logging.getLogger('art').setLevel(logging.WARNING)


# --------------------------------------------------------------------------------------------------------- data
def feature_names(n):
    return [f'len_{i}' for i in range(1, n + 1)] + [f'iat_{i}' for i in range(1, n + 1)] + [f'dir_{i}' for i in range(1, n + 1)]


def read_data(ds, n, frac, seed, min_family=0, max_benign=0):
    """Features (float), label (0 benign / 1 bot), family, number of real (non-padding) packets among the first n,
    and the row index in the dataset CSV. Bot families with fewer than min_family flows are dropped: they leave too
    few flows for the training and test data of attacker and defender. If there are more than max_benign benign
    flows, a seeded random sample of max_benign of them is kept (all bot flows are kept).
    Also returns the dropped families and the number of benign flows before the sampling."""
    df = pd.read_csv(f'../{ds}/dataset/{ds}_packets.csv', usecols=['category', 'label', 'n_packets'] + feature_names(20))
    sizes = df.category[df.label == 1].value_counts()
    small = sizes[sizes < min_family].to_dict()
    df = df[~((df.label == 1) & df.category.isin(small))]
    benign = df.index[df.label == 0]
    if max_benign and len(benign) > max_benign:
        drop = np.random.RandomState(seed).choice(benign, len(benign) - max_benign, replace=False)
        df = df.drop(index=drop)  # keeps the row order and the row index of the CSV
    if frac < 1:  # for debugging only: stratified subsample
        df = df.groupby('category', group_keys=False).sample(frac=frac, random_state=seed)
    X = df[feature_names(n)].to_numpy(np.float64)
    y = df.label.to_numpy(int)
    nreal = np.minimum(df.n_packets.to_numpy(), n)
    return X, y, df.category.to_numpy(), nreal, df.index.to_numpy(), small, len(benign)


def split(cat, seed):
    """50/50 attacker (A) / defender (D) split, stratified by family, then 80/20 train/test of each half.
    Returns the indices of A-train, A-test, D-train and D-test."""
    idx = np.arange(len(cat))
    iA, iD = train_test_split(idx, test_size=0.5, random_state=seed, stratify=cat)
    iA_tr, iA_te = train_test_split(iA, test_size=0.2, random_state=seed, stratify=cat[iA])
    iD_tr, iD_te = train_test_split(iD, test_size=0.2, random_state=seed, stratify=cat[iD])
    return iA_tr, iA_te, iD_tr, iD_te


def load_options(ds, run):
    """Options of an earlier run (written by main), to rebuild the same data and split."""
    with open(f'../{ds}/adv_samples/{run}_options.json') as f:
        return argparse.Namespace(**json.load(f))


def load_adv(ds, run, atk, party, csv_row, n):
    """Adversarial samples of a run: features, position in the data of read_data, and step."""
    d = pd.read_csv(f'../{ds}/adv_samples/{run}_{atk}_{party}.csv')
    pos = pd.Series(np.arange(len(csv_row)), index=csv_row).loc[d.row].to_numpy()
    return d[feature_names(n)].to_numpy(np.float64), pos, d.step.to_numpy()


def rf(a):
    return RandomForestClassifier(n_estimators=a.trees, n_jobs=-1, random_state=a.seed)


# -------------------------------------------------------------------------------------------------- bot check
def upper_bounds(X, step, ds, n):
    """Per-sample upper bound of every feature when the forward packets among the first `step` packets are
    manipulated (the lower bound is X itself: values can only increase). The attacker controls only the bot, i.e.
    the packets in forward direction (dir = +1, the direction of the first packet of the flow); backward packets,
    padding (dir 0), iat_1 and all directions stay unchanged."""
    hi = X.copy()
    fwd = X[:, 2 * n:2 * n + step] == 1                                                 # forward packets 1..step
    hi[:, :step] = np.where(fwd, np.maximum(X[:, :step], MAX_LEN[ds]), X[:, :step])     # len_1..len_step
    hi[:, n + 1:n + step] = np.where(fwd[:, 1:], np.maximum(X[:, n + 1:n + step], IDLE_US),
                                     X[:, n + 1:n + step])                              # iat_2..iat_step
    return hi


def bounds_per_step(X, rows, steps, ds, n):
    """upper_bounds for samples with different steps"""
    hi = np.empty((len(rows), X.shape[1]))
    for st in np.unique(steps):
        m = steps == st
        hi[m] = upper_bounds(X[rows[m]], st, ds, n)
    return hi


def postprocess(xa, x0, hi, ds, n, up):
    """Round to the resolution of the data (to the nearest value, or up for the rows where `up` is set) and scale
    the added delay down if the sum of the IATs exceeds the active timeout. x0 and hi lie on the grid, so the result
    stays within [x0, hi]."""
    g = IAT_STEP[ds]
    xa = np.clip(xa, x0, hi)
    rnd = lambda v: np.where(up[:, None], np.ceil(np.round(v, 6)), np.rint(v))
    xa[:, :n] = rnd(xa[:, :n])
    xa[:, n:2 * n] = rnd(xa[:, n:2 * n] / g) * g
    xa = np.minimum(xa, hi)
    add = xa[:, n:2 * n] - x0[:, n:2 * n]
    excess = xa[:, n:2 * n].sum(1) - ACTIVE_US
    over = (excess > 0) & (add.sum(1) > 0)
    if over.any():
        scale = 1 - excess[over] / add[over].sum(1)
        xa[over, n:2 * n] = x0[over, n:2 * n] + np.floor(add[over] * scale[:, None] / g) * g
    return xa


def attack_tasks(bots, nreal, n, max_attack):
    """(row, step) pairs of all attacks: per step all bot flows with at least `step` real packets."""
    rows, steps = [], []
    for step in range(1, n + 1):
        r = bots[nreal[bots] >= step]
        if max_attack:
            r = r[:max_attack]
        rows.append(r)
        steps.append(np.full(len(r), step))
    return np.concatenate(rows), np.concatenate(steps)


# ------------------------------------------------------------------------------------------------ HopSkipJump
_TREES, _POOL = None, None   # model and benign start candidates of a worker process


class AttackAborted(Exception):
    """HSJ exceeded its query budget or produced non-finite values: the flow stays unchanged."""


class ConsistentHopSkipJump(HopSkipJump):
    """ART's HSJ with one correction: its binary search checks a sample computed in float64 but returns the float32
    version. With tree splits on discrete values both can lie on different sides of a split; the returned sample is
    then not adversarial and the step size search halves epsilon (nearly) forever. Here the same float32 sample is
    checked and returned."""
    @staticmethod
    def _interpolate(current_sample, original_sample, alpha, norm):
        return HopSkipJump._interpolate(current_sample.astype(np.float64), original_sample.astype(np.float64),
                                        np.float64(alpha), norm).astype(np.float32)


def _init_worker(path):
    global _TREES, _POOL
    d = joblib.load(path)
    assert list(d['model'].classes_) == [0, 1]
    _TREES, _POOL = [e.tree_ for e in d['model'].estimators_], d['pool']


def _classes(x):
    """Classes of the worker's Random Forest, computed from the trees directly: the same result as model.predict
    (soft vote, float32 input) without its per-call overhead. HSJ queries the model thousands of times per sample."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    proba = np.zeros((len(x), 2))
    for t in _TREES:
        v = t.predict(x)
        proba += v / v.sum(axis=1, keepdims=True)
    return proba.argmax(axis=1)


def _hsj_chunk(x0, hi, hsj_kw, seed, ds, n, init):
    """HopSkipJump for every sample of a chunk, in the normalized space z in [0, 1]: x = x0 + z * (hi - x0), so HSJ
    searches only within the bounds of the bot check.

    Start point: HSJ needs a point that is already classified as benign. With init='benign', init_size benign
    training flows of the party are tried first: their values replace the manipulable values of the bot flow
    (clipped to the bounds). If none of them is classified as benign, or with init='random', init_size uniform draws
    within the bounds are tried (HSJ's default). The start point is moved towards the bot flow by a binary search,
    then HSJ minimizes the change. Returns the rounded samples, the result code (START) and whether a sample was
    rounded up."""
    np.random.seed(seed)  # HSJ's gradient estimation draws from the global numpy RNG
    rs = np.random.RandomState(seed)
    out = x0.copy()
    start = np.zeros(len(x0), int)
    d = x0.shape[1]
    thr = 1 / (d * np.sqrt(d))  # threshold of the binary search for the start point
    max_queries = 1000 * max(hsj_kw['max_iter'], 1)  # HSJ needs about 20 model calls per iteration
    for r in np.flatnonzero(_classes(x0) == 1):  # flows already classified as benign stay unchanged
        rng = hi[r] - x0[r]
        mask = rng > 0
        if not mask.any():
            continue
        base = x0[r]
        f32 = lambda z: np.asarray(z, np.float32)  # ART works in float32: check exactly what it will see
        benign = lambda z, base=base, rng=rng: _classes(base + f32(z) * rng) == 0
        img = None
        if init == 'benign' and len(_POOL):
            cand = _POOL[rs.randint(0, len(_POOL), hsj_kw['init_size'])]
            cand = np.clip((cand - base) / np.where(mask, rng, 1), 0, 1) * mask
            hit = np.flatnonzero(benign(cand))
            if len(hit):
                img, start[r] = cand[hit[0]], 1
        if img is None:
            draws = rs.uniform(0, 1, size=(hsj_kw['init_size'], d)) * mask
            hit = np.flatnonzero(benign(draws))
            if not len(hit):
                start[r] = 3  # no benign start point: the flow stays unchanged
                continue
            img, start[r] = draws[hit[0]], 2
        lo, up = 0.0, 1.0
        while up - lo > thr:  # binary search on the line towards the bot flow (z = 0)
            mid = (lo + up) / 2
            if benign((mid * img)[None])[0]:
                up = mid
            else:
                lo = mid
        calls = [0]

        def predict(z, base=base, rng=rng):
            calls[0] += 1
            if calls[0] > max_queries or not np.isfinite(z).all():
                raise AttackAborted
            return np.eye(2)[_classes(base + z * rng)]

        clf = BlackBoxClassifier(predict, input_shape=(d,), nb_classes=2, clip_values=(0.0, 1.0))
        try:
            with np.errstate(invalid='ignore', divide='ignore'):
                z = ConsistentHopSkipJump(clf, targeted=True, verbose=False, **hsj_kw).generate(
                    np.zeros((1, d), np.float32), y=np.array([[1.0, 0.0]]), mask=mask[None].astype(np.float32),
                    x_adv_init=f32(up * img)[None])
        except AttackAborted:
            start[r] = 4
            continue
        out[r] = base + z[0] * rng

    # Round to the nearest value: HSJ spreads tiny changes over all allowed features, rounding them up would add one
    # byte / one time unit to nearly every manipulated value. Round up only where the nearest value no longer evades
    # the model but the rounded-up one does.
    near = postprocess(out, x0, hi, ds, n, np.zeros(len(x0), bool))
    ceil = postprocess(out, x0, hi, ds, n, np.ones(len(x0), bool))
    up = (start == 1) | (start == 2)
    up &= (_classes(near) == 1) & (_classes(ceil) == 0)
    return np.where(up[:, None], ceil, near), start, up


def hsj_attack(party, model, X, y, nreal, test_idx, benign_train, a, log):
    """HSJ samples for all bot flows of test_idx and steps 1..n, in parallel processes.
    benign_train: the party's own benign training flows (start candidates).
    Returns (samples, rows, steps, result codes, rounded up)."""
    n = a.num_packets
    pool = X[np.random.default_rng(a.seed).choice(benign_train, min(a.benign_pool, len(benign_train)), replace=False)]
    bots = test_idx[y[test_idx] == 1]
    tasks = []
    for step in range(1, n + 1):
        rows = bots[nreal[bots] >= step]
        if a.max_attack:
            rows = rows[:a.max_attack]
        for c in range(0, len(rows), a.chunk):
            tasks.append((step, rows[c:c + a.chunk]))
    total = sum(len(r) for _, r in tasks)
    log(f'{party} hsj: {total} attacks ({len(bots)} bot test flows, steps 1..{n}), {len(tasks)} tasks, {a.workers} workers')
    if not tasks:
        return np.empty((0, X.shape[1])), *(np.empty(0, int) for _ in range(4))

    hsj_kw = dict(max_iter=a.hsj_max_iter, max_eval=a.hsj_max_eval, init_eval=a.hsj_init_eval,
                  init_size=a.hsj_init_size, batch_size=a.hsj_batch)
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, 'model.joblib')
    joblib.dump({'model': model, 'pool': pool}, path)
    res, t0, done = {}, time.time(), 0
    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(path,)) as ex:
        futs = {}
        for k, (step, rows) in enumerate(tasks):
            hi = upper_bounds(X[rows], step, a.dataset, n)
            futs[ex.submit(_hsj_chunk, X[rows], hi, hsj_kw, a.seed * 100_003 + k, a.dataset, n, a.hsj_init)] = k
        for f in as_completed(futs):
            k = futs[f]
            res[k] = f.result()
            done += len(tasks[k][1])
            if done == total or len(res) % max(1, len(tasks) // 20) == 0:
                el = time.time() - t0
                log(f'  {party} hsj: {done}/{total} done, {el / 60:.1f} min, eta {el / done * (total - done) / 60:.1f} min')
    os.remove(path)
    os.rmdir(tmp)
    xa = np.vstack([res[k][0] for k in range(len(tasks))])
    start = np.concatenate([res[k][1] for k in range(len(tasks))])
    up = np.concatenate([res[k][2] for k in range(len(tasks))]).astype(int)
    rows = np.concatenate([r for _, r in tasks])
    steps = np.concatenate([np.full(len(r), s) for s, r in tasks])
    return xa, rows, steps, start, up


def load_hsj(run, party, X, csv_row, rows_exp, steps_exp, ds, n):
    """HSJ samples of an earlier run (--reuse-hsj). The run must have the same data, split and options: checked via
    the (row, step) pairs and the bounds of the bot check."""
    d = pd.read_csv(f'../{ds}/adv_samples/{run}_hsj_{party}.csv')
    pos = pd.Series(np.arange(len(csv_row)), index=csv_row).loc[d.row].to_numpy()
    assert set(zip(pos, d.step)) == set(zip(rows_exp, steps_exp)), f'{run}: other flows / steps than this run'
    xa = d[feature_names(n)].to_numpy(np.float64)
    st = d.step.to_numpy()
    hi = bounds_per_step(X, pos, st, ds, n)
    assert (xa >= X[pos]).all() and (xa <= hi).all(), f'{run}: samples outside the bounds of this run'
    return xa, pos, st, d.start.to_numpy(), d.rounded_up.to_numpy()


# -------------------------------------------------------------------------------------------------------- PGD
class MLPSubstitute:
    """Differentiable substitute model of PGD: MLP (ReLU) on log1p(length, IAT) and direction, standardized. Trained
    on the party's own training data: benign flows subsampled to --mlp-benign, bot flows oversampled to the same
    number."""

    def __init__(self, a):
        self.n, self.a = a.num_packets, a
        self.m = MLPClassifier(hidden_layer_sizes=tuple(a.mlp_hidden), early_stopping=True, max_iter=300,
                               random_state=a.seed)

    def _u(self, x):
        u = x.astype(np.float64).copy()
        u[:, :2 * self.n] = np.log1p(u[:, :2 * self.n])
        return (u - self.mu) / self.sd

    def fit(self, X, y):
        rng = np.random.default_rng(self.a.seed)
        ben, bot = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        ben = rng.choice(ben, min(len(ben), self.a.mlp_benign), replace=False)
        bot = rng.choice(bot, len(ben), replace=len(bot) < len(ben))
        i = rng.permutation(np.r_[ben, bot])
        u = X[i].astype(np.float64).copy()
        u[:, :2 * self.n] = np.log1p(u[:, :2 * self.n])
        self.mu, self.sd = u.mean(0), np.where(u.std(0) > 0, u.std(0), 1)
        self.m.fit(self._u(X[i]), y[i])
        assert self.m.out_activation_ == 'logistic' and list(self.m.classes_) == [0, 1]
        return self

    def p_bot(self, x):
        return self.m.predict_proba(self._u(x))[:, 1]

    def predict(self, x):
        return (self.p_bot(x) >= 0.5).astype(int)

    def logit_grad(self, x):
        """Logit of the class bot and its gradient with respect to x (backpropagation through the ReLU layers)."""
        h, masks = self._u(x), []
        W, b = self.m.coefs_, self.m.intercepts_
        for Wl, bl in zip(W[:-1], b[:-1]):
            h = h @ Wl + bl
            masks.append(h > 0)
            h = np.maximum(h, 0)
        logit = (h @ W[-1] + b[-1])[:, 0]
        g = np.tile(W[-1][:, 0], (len(x), 1))
        for Wl, mk in zip(W[-2::-1], masks[::-1]):
            g = (g * mk) @ Wl.T
        g = g / self.sd
        g[:, :2 * self.n] /= 1 + x[:, :2 * self.n]  # d log1p(x) / dx
        return logit, g


def pgd_attack(sub, x0, hi, a, ds, n, log, party):
    """Targeted L-inf PGD (Madry et al.) against the MLP substitute, in the normalized space z in [0, 1]
    (x = x0 + z * (hi - x0), only the manipulable values). For every sample, the smallest budget of --pgd-eps is kept
    for which the rounded sample reaches P(benign) >= --pgd-conf on the substitute."""
    rng = hi - x0
    mask = rng > 0
    out, start, up = x0.copy(), np.zeros(len(x0), int), np.zeros(len(x0), bool)
    todo = np.flatnonzero((sub.predict(x0) == 1) & mask.any(1))
    start[todo] = 3
    target = 1 - a.pgd_conf  # P(bot) that has to be reached
    for eps in a.pgd_eps:
        if not len(todo):
            break
        x0t, rt, mt = x0[todo], rng[todo], mask[todo]
        z = np.zeros_like(x0t)
        alpha = 2.5 * eps / a.pgd_iter
        for _ in range(a.pgd_iter):
            _, g = sub.logit_grad(x0t + z * rt)
            z = np.clip(z - alpha * np.sign(g * rt), 0, min(eps, 1)) * mt  # descend on the logit of the class bot
        x = x0t + z * rt
        near = postprocess(x, x0t, hi[todo], ds, n, np.zeros(len(todo), bool))
        ceil = postprocess(x, x0t, hi[todo], ds, n, np.ones(len(todo), bool))
        ok_n, ok_c = sub.p_bot(near) <= target, sub.p_bot(ceil) <= target
        ok = ok_n | ok_c
        out[todo[ok]] = np.where(ok_n[ok, None], near[ok], ceil[ok])
        start[todo[ok]] = 1
        up[todo[ok & ~ok_n]] = True
        log(f'  {party} pgd: eps {eps}: {int(ok.sum())} of {len(todo)} remaining samples found')
        todo = todo[~ok]
    return out, start, up


# ---------------------------------------------------------------------------------------------------- mimicry
def mimicry_attack(model, x0, hi, pool, a, ds, n, seed):
    """Traffic morphing: every manipulable value of the bot flow is replaced by the value of a benign template flow
    (the party's own benign training flows), clipped to the bounds (values only increase) and rounded by
    postprocess(). Of --mimic-candidates random templates, the one that the attacked model classifies as benign with
    the smallest change (sum of the increases, each normalized by its allowed range) is used."""
    rs = np.random.RandomState(seed)
    rng = hi - x0
    mask = rng > 0
    out, start, up = x0.copy(), np.zeros(len(x0), int), np.zeros(len(x0), bool)
    todo = np.flatnonzero((model.predict(x0) == 1) & mask.any(1))
    K = min(a.mimic_candidates, len(pool))
    for c in range(0, len(todo), a.mimic_batch):
        r = todo[c:c + a.mimic_batch]
        cand = pool[np.stack([rs.choice(len(pool), K, replace=False) for _ in r])]          # (samples, K, features)
        lo3, hi3 = np.repeat(x0[r], K, 0), np.repeat(hi[r], K, 0)
        t = postprocess(np.clip(cand.reshape(-1, x0.shape[1]), lo3, hi3), lo3, hi3, ds, n, np.zeros(len(lo3), bool))
        cost = ((t - lo3) / np.where(hi3 > lo3, hi3 - lo3, 1)).sum(1).reshape(len(r), K)
        ok = (model.predict(t) == 0).reshape(len(r), K)
        cost = np.where(ok, cost, np.inf)
        best = cost.argmin(1)
        found = ok.any(1)
        t = t.reshape(len(r), K, -1)
        out[r[found]] = t[found, best[found]]
        start[r] = np.where(found, 1, 3)
    return out, start, up


# ---------------------------------------------------------------------------------------------- run the attacks
def run_attacks(a, X, y, nreal, csv_row, iA_tr, iA_te, iD_tr, iD_te, RF_A, RF_BD, log):
    """Adversarial samples of every attack in --attacks, for the attacker (A, against the attacker's models) and for
    the defender (D, against its own models, to train the evasion detectors). Saves them and returns
    {attack: {party: (samples, rows, steps, result codes, rounded up)}} and the PGD substitutes."""
    n, ds = a.num_packets, a.dataset
    adv, subs = {}, {}
    parties = {'A': (RF_A, iA_tr, iA_te), 'D': (RF_BD, iD_tr, iD_te)}
    if 'pgd' in a.attacks:
        for p, (_, tr, te) in parties.items():
            t = time.time()
            subs[p] = MLPSubstitute(a).fit(X[tr], y[tr])
            pr = subs[p].predict(X[te])
            log(f'MLP_{p} (PGD substitute) trained in {(time.time() - t) / 60:.1f} min; on {p}-test: recall '
                f'{pr[y[te] == 1].mean():.3f}, FPR {pr[y[te] == 0].mean():.5f}')
    for atk in a.attacks:
        adv[atk] = {}
        for p, (model, tr, te) in parties.items():
            bots = te[y[te] == 1]
            rows, steps = attack_tasks(bots, nreal, n, a.max_attack)
            t = time.time()
            if atk == 'hsj' and a.reuse_hsj:
                res = load_hsj(a.reuse_hsj, p, X, csv_row, rows, steps, ds, n)
                log(f'{p} hsj: {len(res[0])} samples loaded from {a.reuse_hsj}_hsj_{p}.csv')
            elif atk == 'hsj':
                res = hsj_attack(p, model, X, y, nreal, te, tr[y[tr] == 0], a, log)
            else:
                hi = bounds_per_step(X, rows, steps, ds, n)
                if atk == 'pgd':
                    xa, start, up = pgd_attack(subs[p], X[rows], hi, a, ds, n, log, p)
                else:
                    ben_tr = tr[y[tr] == 0]
                    pool = X[np.random.default_rng(a.seed).choice(ben_tr, min(a.benign_pool, len(ben_tr)), replace=False)]
                    xa, start, up = mimicry_attack(model, X[rows], hi, pool, a, ds, n, a.seed + (p == 'D'))
                res = (xa, rows, steps, start, up.astype(int))
            xa, rows, st, sp, up = res
            log(f'{p} {atk}: {len(rows)} samples in {(time.time() - t) / 60:.1f} min; '
                + ', '.join(f'{START[c]} {int((sp == c).sum())}' for c in START if (sp == c).any()))
            adv[atk][p] = res
            pd.DataFrame(xa.astype(np.int64), columns=feature_names(n)).assign(
                row=csv_row[rows], step=st, start=sp, rounded_up=up)[['row', 'step', 'start', 'rounded_up'] + feature_names(n)].to_csv(
                f'../{ds}/adv_samples/{a.name}_{atk}_{p}.csv', index=False)
    return adv, subs


# ------------------------------------------------------------------------------------------------- evaluation
def added_values(xa, x0, n):
    """Per sample: added bytes and added delay [ms]."""
    return pd.DataFrame({'added_bytes': (xa - x0)[:, :n].sum(1), 'added_delay_ms': (xa - x0)[:, n:2 * n].sum(1) / 1000})


def evaluate(a, X, y, iA_te, iD_te, RF_A, RF_BD, adv, subs, log, out):
    """Trains the evasion detectors on the defender's samples of different sets of attacks (plus the benign D-test
    flows) and evaluates them, alone and in the cascade with RF_BD, on the attacker's samples of every attack:
      <attack>          trained on this attack only
      all_but_<attack>  trained on the two other attacks (tested on <attack>, the attack was never seen)
      all               trained on all attacks
    Recall columns: rf_a = RF_A, substitute = the attacked substitute (MLP_A for PGD, RF_A otherwise), rf_bd = RF_BD,
    ed = evasion detector alone, cascade = RF_BD or evasion detector. FPR on the benign A-test flows.
    Outputs <name>_ed_steps.csv (per step; step 0 = clean bot flows) and <name>_ed.csv (all steps pooled)."""
    n = a.num_packets
    atks = list(adv)
    sets = {t: [t] for t in atks}
    if len(atks) > 2:
        sets.update({f'all_but_{t}': [u for u in atks if u != t] for t in atks})
    sets['all'] = atks
    ben_D = iD_te[y[iD_te] == 0]
    EDs = {}
    for name, ts in sets.items():
        xb = np.vstack([adv[t]['D'][0] for t in ts])
        EDs[name] = rf(a).fit(np.vstack([xb, X[ben_D]]), np.r_[np.ones(len(xb), int), np.zeros(len(ben_D), int)])
    log('evasion detectors trained: ' + ', '.join(f'{k} ({"+".join(v)})' for k, v in sets.items()))

    benA, botA = iA_te[y[iA_te] == 0], iA_te[y[iA_te] == 1]
    bd_ben, bd_bot = RF_BD.predict(X[benA]), RF_BD.predict(X[botA])
    fpr = {}
    for e, m in EDs.items():
        pe = m.predict(X[benA])
        fpr[e] = (pe.mean(), (bd_ben | pe).mean())
    rows = []
    for atk in atks:
        xa, ra, st = adv[atk]['A'][:3]
        p_a = RF_A.predict(xa)
        p_sub = subs['A'].predict(xa) if atk == 'pgd' else p_a
        p_bd = RF_BD.predict(xa)
        eff = added_values(xa, X[ra], n)
        changed = (xa != X[ra]).any(1)
        for e, m in EDs.items():
            p_ed = m.predict(xa)
            p_clean = m.predict(X[botA])
            base = dict(test_attack=atk, ed_train=e, seen=(atk in sets[e]))
            rows.append({**base, 'step': 0, 'n': len(botA), 'recall_rf_bd': bd_bot.mean(), 'recall_ed': p_clean.mean(),
                         'recall_cascade': (bd_bot | p_clean).mean()})
            for s in np.unique(st):
                k = st == s
                c = eff[k & changed]
                rows.append({**base, 'step': s, 'n': int(k.sum()), 'changed': changed[k].mean(),
                             'recall_rf_a': p_a[k].mean(), 'recall_substitute': p_sub[k].mean(),
                             'recall_rf_bd': p_bd[k].mean(), 'recall_ed': p_ed[k].mean(),
                             'recall_cascade': (p_bd[k] | p_ed[k]).mean(),
                             'med_added_bytes': c.added_bytes.median(), 'med_added_delay_ms': c.added_delay_ms.median()})
            rows.append({**base, 'step': -1, 'n': len(xa), 'changed': changed.mean(), 'recall_rf_a': p_a.mean(),
                         'recall_substitute': p_sub.mean(), 'recall_rf_bd': p_bd.mean(), 'recall_ed': p_ed.mean(),
                         'recall_cascade': (p_bd | p_ed).mean(), 'med_added_bytes': eff.added_bytes[changed].median(),
                         'med_added_delay_ms': eff.added_delay_ms[changed].median()})
    res = pd.DataFrame(rows)
    res['fpr_rf_bd'] = bd_ben.mean()
    res['fpr_ed'] = res.ed_train.map(lambda e: fpr[e][0])
    res['fpr_cascade'] = res.ed_train.map(lambda e: fpr[e][1])
    res = res.round(5)
    res[res.step >= 0].to_csv(out + '_ed_steps.csv', index=False)
    pooled = res[res.step == -1].drop(columns='step')
    pooled.to_csv(out + '_ed.csv', index=False)

    log('\nper attack (all steps pooled; changed = share of samples that the attack changed; median added bytes and '
        'delay over the changed samples):')
    log(pooled.drop_duplicates('test_attack')[['test_attack', 'n', 'changed', 'recall_rf_a', 'recall_substitute',
                                               'recall_rf_bd', 'med_added_bytes', 'med_added_delay_ms']].to_string(index=False))
    log('\nrecall of the cascade (rows: evasion detector trained on; columns: attack of the attacker\'s samples):')
    log(pooled.pivot(index='ed_train', columns='test_attack', values='recall_cascade').round(3).to_string())
    log('\nFPR on the benign A-test flows (RF_BD alone: %.5f):' % bd_ben.mean())
    log(pd.DataFrame(fpr, index=['fpr_ed', 'fpr_cascade']).T.round(5).to_string())


# ------------------------------------------------------------------------------------------------------- main
def main(a):
    os.makedirs(f'../{a.dataset}/results', exist_ok=True)
    os.makedirs(f'../{a.dataset}/adv_samples', exist_ok=True)
    out = f'../{a.dataset}/results/{a.name}'
    logf = open(out + '.txt', 'w')

    def log(s):
        print(s, flush=True)
        print(s, file=logf, flush=True)

    log(f'{datetime.now()}\n{vars(a)}')
    with open(f'../{a.dataset}/adv_samples/{a.name}_options.json', 'w') as f:
        json.dump(vars(a), f, indent=1)
    n = a.num_packets
    X, y, cat, nreal, csv_row, small, n_benign = read_data(a.dataset, n, a.sample_frac, a.seed, a.min_family, a.max_benign)
    log(f'bot families dropped because of less than {a.min_family} flows: {small or "none"}')
    if a.max_benign and n_benign > a.max_benign:
        log(f'benign flows: random sample of {a.max_benign} out of {n_benign}')
    log(f'{len(y)} flows: ' + ', '.join(f'{k} {v}' for k, v in pd.Series(cat).value_counts().items()))
    iA_tr, iA_te, iD_tr, iD_te = split(cat, a.seed)
    for s, i in [('A train', iA_tr), ('A test', iA_te), ('D train', iD_tr), ('D test', iD_te)]:
        log(f'{s}: {int((y[i] == 0).sum())} benign, {int((y[i] == 1).sum())} bot')

    t = time.time()
    RF_A = rf(a).fit(X[iA_tr], y[iA_tr])
    RF_BD = rf(a).fit(X[iD_tr], y[iD_tr])
    log(f'RF_A, RF_BD trained in {(time.time() - t) / 60:.1f} min')

    adv, subs = run_attacks(a, X, y, nreal, csv_row, iA_tr, iA_te, iD_tr, iD_te, RF_A, RF_BD, log)
    evaluate(a, X, y, iA_te, iD_te, RF_A, RF_BD, adv, subs, log, out)
    log(f'{datetime.now()} done')
    logf.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, choices=['cic', 'tii', 'cesnet'])
    p.add_argument('--name', required=True, help='name of the run (file names of all outputs)')
    p.add_argument('--attacks', default='hsj,pgd,mimicry', type=lambda s: s.split(','), help='comma-separated')
    p.add_argument('--num_packets', type=int, default=20, help='first n packets used as features (at most 20)')
    p.add_argument('--trees', type=int, default=100, help='trees of every Random Forest')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--min-family', type=int, default=100, help='bot families with fewer flows are dropped (0 = keep all)')
    p.add_argument('--max-benign', type=int, default=1_000_000,
                   help='random sample of at most this many benign flows (0 = keep all)')
    p.add_argument('--sample-frac', type=float, default=1.0, help='stratified subsample of the dataset, for debugging')
    p.add_argument('--max-attack', type=int, default=0,
                   help='attack at most this many bot flows per party and step, for debugging (0 = all)')
    # HSJ
    p.add_argument('--workers', type=int, default=os.cpu_count(), help='processes for the HSJ attack')
    p.add_argument('--chunk', type=int, default=8, help='flows per HSJ task (also determines the random seeds)')
    p.add_argument('--hsj-max-iter', type=int, default=50)
    p.add_argument('--hsj-max-eval', type=int, default=10000)
    p.add_argument('--hsj-init-eval', type=int, default=100)
    p.add_argument('--hsj-init-size', type=int, default=100, help='start candidates tried per sample (benign and random each)')
    p.add_argument('--hsj-init', default='benign', choices=['benign', 'random'],
                   help='HSJ start points: benign training flows of the party first, then random values; or random only')
    p.add_argument('--hsj-batch', type=int, default=1024, help='HSJ queries per model call')
    p.add_argument('--benign-pool', type=int, default=10000,
                   help='benign training flows per party used as HSJ start candidates and mimicry templates')
    p.add_argument('--reuse-hsj', default='', help='load the HSJ samples of this earlier run (same options) instead of attacking again')
    # PGD
    p.add_argument('--pgd-eps', type=lambda s: [float(v) for v in s.split(',')],
                   default=[0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
                   help='PGD budgets (L-inf, share of the allowed range of each value), tried from small to large')
    p.add_argument('--pgd-iter', type=int, default=50, help='PGD iterations per budget')
    p.add_argument('--pgd-conf', type=float, default=0.9, help='P(benign) on the MLP substitute that PGD has to reach')
    p.add_argument('--mlp-hidden', type=lambda s: [int(v) for v in s.split(',')], default=[128, 64])
    p.add_argument('--mlp-benign', type=int, default=100000, help='benign training flows of the MLP substitute (bots oversampled)')
    # mimicry
    p.add_argument('--mimic-candidates', type=int, default=200, help='random benign templates tried per sample')
    p.add_argument('--mimic-batch', type=int, default=200, help='samples per model call of the mimicry attack')
    main(p.parse_args())
