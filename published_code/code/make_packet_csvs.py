"""Build the per-packet dataset CSVs: the first N = 20 packets of every bidirectional 2-tuple flow (key: the
unordered pair of IP addresses; active timeout 60 s, idle timeout 5 s).

Output columns (one row per flow):
    file, [split,] flow_start_us, src_ip, dst_ip, n_packets, category, label,
    len_1..len_N, iat_1..iat_N, dir_1..dir_N

    len   packet length in bytes. CIC-IDS2017 and TII-SSRC-23: IP total length of every packet (what an observer of
          IPsec ESP traffic sees). CESNET-CC25: payload length from the per-packet information (PPI) of the dataset;
          packets without payload are not in the PPI.
    iat   inter-arrival time in microseconds to the previous packet of the same flow; iat_1 = 0. Negative values
          (out-of-order capture timestamps) are set to 0. CESNET-CC25 bot timestamps are floored to ms, the
          resolution of the benign timestamps.
    dir   1 = same direction as the first packet of the flow (src_ip -> dst_ip), -1 = reverse direction.
    Flows with fewer than N packets are zero-padded (len, iat and dir = 0).
    category is the botnet family (or 'Benign'), label 1 = bot, 0 = benign. src_ip, dst_ip, flow_start_us, file and
    split are metadata, not features.

Usage (from this directory):
    # CIC-IDS2017 and TII-SSRC-23: first extract the flows from the PCAPs with go-flows and go-flows_ipsec_2tuple.json,
    # one output file <flows dir>/<dataset>__<name>.csv per PCAP, e.g.
    go-flows run features go-flows_ipsec_2tuple.json export csv <flows dir>/cic__Friday.csv source libpcap Friday-WorkingHours.pcap
    python make_packet_csvs.py cic --flows <flows dir> --out ../cic/dataset/cic_packets.csv --min-packets 3 --dedup
    python make_packet_csvs.py tii --flows <flows dir> --out ../tii/dataset/tii_packets.csv --min-packets 3 --dedup
    # CESNET-CC25: the 5-tuple records of the dataset (with their PPI) are split into packets and re-aggregated into
    # 2-tuple flows; --cesnet-dir is the directory with botnet/<id>/{train,test}.csv and benign/{train,test}.csv
    python make_packet_csvs.py cesnet --cesnet-dir <CESNET-CC25 csv dir> --out ../cesnet/dataset/cesnet_packets.csv --min-packets 3 --dedup
    # only filter / deduplicate an existing CSV: add --skip-build
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

N = 20
ACTIVE_US, IDLE_US = 60_000_000, 5_000_000
LCOL, ICOL, DCOL = 'accumulate(ipTotalLength)', 'accumulate(_interPacketTimeMicroseconds)', 'accumulate(flowDirection)'
FEATURES = [f'len_{i}' for i in range(1, N + 1)] + [f'iat_{i}' for i in range(1, N + 1)] + [f'dir_{i}' for i in range(1, N + 1)]


# ----------------------------------------------------------------------------------------------------- labels
def utc(day, h, m):
    """CIC-IDS2017 local time (UTC-3) of July 2017 -> unix seconds."""
    return (pd.Timestamp(2017, 7, day, h, m) + pd.Timedelta(hours=3) - pd.Timestamp(1970, 1, 1)).total_seconds()


CIC_ATTACKER_HOSTS = ['172.16.0.1', '205.174.165.73']   # external attacker / C&C addresses of CIC-IDS2017


def label_cic(meta, day):
    """CIC-IDS2017 labels from the attack schedule of the dataset: Botnet ARES (Friday 10:00-11:04, traffic to/from
    205.174.165.73) -> 'ARES', all other flows 'Benign'. Other attack traffic is dropped (not labelled benign): every
    flow of the attacker hosts 172.16.0.1 and 205.174.165.73 outside the ARES window (all days), and the Thursday
    port scan of the victim 192.168.10.8 (15:02-15:47). Returns the category and the flows to keep."""
    s, d, t = meta.src_ip, meta.dst_ip, meta.flow_start_us / 1e6
    cat = pd.Series('Benign', index=meta.index)
    keep = pd.Series(True, index=meta.index)
    if day == 'Friday':
        bot = ((s == '205.174.165.73') | (d == '205.174.165.73')) & (t > utc(7, 10, 0)) & (t < utc(7, 11, 4))
        cat[bot] = 'ARES'
    else:
        bot = pd.Series(False, index=meta.index)
    attacker = s.isin(CIC_ATTACKER_HOSTS) | d.isin(CIC_ATTACKER_HOSTS)
    keep &= ~(attacker & ~bot)
    if day == 'Thursday':
        keep &= ~(((s == '192.168.10.8') | (d == '192.168.10.8')) & (t > utc(6, 15, 2)) & (t < utc(6, 15, 47)))
    return cat, keep


def label_tii(meta, fname):
    """TII-SSRC-23: every flow of a pcap under malicious/mirai-botnet is 'Mirai', everything under benign/ is benign."""
    return pd.Series('Mirai' if fname.startswith('malicious') else 'Benign', index=meta.index), pd.Series(True, index=meta.index)


LABELERS = {'cic': label_cic, 'tii': label_tii}


# ----------------------------------------------------------------------------------------------- go-flows output
def first_tokens(col, n, prepend_zero=False):
    """'[a b c ...]' -> n x N int matrix of the first n tokens, zero padded (lists can be very long, so split lazily)."""
    out = np.zeros((len(col), N), dtype=np.int64)
    for r, s in enumerate(col):
        if not isinstance(s, str) or len(s) <= 2:
            continue
        v = s[1:-1].split(maxsplit=n)[:n]
        if prepend_zero:
            v = ['0'] + v
        v = v[:N]
        if v and v[0] in ('true', 'false'):
            out[r, :len(v)] = [1 if x == 'true' else -1 for x in v]
        else:
            out[r, :len(v)] = np.array(v, dtype=np.int64)
    return out


def from_goflows(ds, flows_dir, out):
    """go-flows output (one CSV per PCAP) -> per-packet dataset CSV with labels."""
    files = sorted(glob.glob(os.path.join(flows_dir, f'{ds}__*.csv')))
    if not files:
        raise SystemExit(f'no go-flows output {ds}__*.csv in {flows_dir}')
    header = True
    if os.path.exists(out):
        os.remove(out)
    for f in files:
        name = os.path.basename(f)[len(ds) + 2:-4]
        n_in = n_out = 0
        for df in pd.read_csv(f, chunksize=200_000, dtype=str):
            meta = pd.DataFrame({'file': name, 'flow_start_us': df.flowStartMicroseconds.astype(np.int64).values,
                                 'src_ip': df.sourceIPAddress.values, 'dst_ip': df.destinationIPAddress.values,
                                 'n_packets': df.packetTotalCount.astype(np.int64).values})
            cat, keep = LABELERS[ds](meta, name)
            meta['category'] = cat.values
            meta['label'] = (cat != 'Benign').astype(int).values
            L = first_tokens(df[LCOL].values, N)
            I = first_tokens(df[ICOL].values, N - 1, prepend_zero=True)
            D = first_tokens(df[DCOL].values, N)
            I[L == 0] = 0                            # padding slots
            # out-of-order capture timestamps (a few us of jitter) give negative IATs: set to 0
            np.clip(I, 0, None, out=I)
            block = pd.concat([meta, pd.DataFrame(np.hstack([L, I, D]), columns=FEATURES)], axis=1)[keep.values]
            block.to_csv(out, mode='a', header=header, index=False)
            header = False
            n_in += len(df); n_out += len(block)
        print(f'{ds} {name}: {n_in} flows, {n_out} kept', flush=True)


# ----------------------------------------------------------------------------------------------------- CESNET
# botnet family of every botnet binary of CESNET-CC25 (directory name -> family)
CESNET_FAMILY = {
    '1-u4': 'Gafgyt', '2-u5': 'Mirai', '3-u6': 'Mirai', '4-u7': 'Mirai', '5-u8': 'Mirai', '6-u8_2': 'Kaiji',
    '7-u6_3': 'Mirai', '8-u8_3': 'Mirai', '9-u0_0': 'Miori', '10-u5_4': 'Hailbot', '11-u6_4': 'Gafgyt',
    '12-u7_4': 'Mirai', '13-u8_4': 'Hailbot', '14-u9': 'Hailbot', '15-u10': 'Mirai', '16-u11': 'Gafgyt',
    '17-u10_3': 'Hailbot', '18-u11_2': 'Mirai', '19-u11_3': 'Mirai', '20-u9_4': 'Gafgyt', '21-u10_4': 'Mirai',
    '22-u11_5': 'Gafgyt', '23-u12_5': 'Gafgyt', '24-u12_6': 'Mirai', '25-u9_7': 'Xorbot', '26-u10_7': 'Gafgyt',
    '27-u12_7': 'Hailbot', '28-u9_8': 'Gafgyt', '29-u10_8': 'Mirai', '30-u11_8': 'Gafgyt', '31-u9_9': 'Gafgyt',
    '32-u12_9': 'Mirai',
}


def explode_ppi(df, floor_ms):
    """5-tuple records -> one row per PPI packet: time [us], length, packet source IP, packet destination IP, record order."""
    T = df.PPI_PKT_TIMES.str.strip('[]').str.split('|')
    Ln = df.PPI_PKT_LENGTHS.str.strip('[]').str.split('|')
    Dr = df.PPI_PKT_DIRECTIONS.str.strip('[]').str.split('|')
    cnt = lambda lists, raw: lists.str.len().where(raw.str.len() > 2, 0).fillna(0).astype(np.int64).values   # '[]' -> 0
    n = cnt(T, df.PPI_PKT_TIMES)
    ok = (n == cnt(Ln, df.PPI_PKT_LENGTHS)) & (n == cnt(Dr, df.PPI_PKT_DIRECTIONS)) & (n > 0)
    df, T, Ln, Dr, n = df[ok], T[ok], Ln[ok], Dr[ok], n[ok]
    t = pd.to_datetime(T.explode(), format='%Y-%m-%dT%H:%M:%S.%f').values.astype('datetime64[us]').astype(np.int64)
    if floor_ms:
        t = t // 1000 * 1000
    # a few bot records contain '--1' (export artifact): any value starting with '-' is the reverse direction
    d = np.where(Dr.explode().str.startswith('-').values, -1, 1).astype(np.int8)
    rep = np.repeat(np.arange(len(df)), n)
    src, dst = df.SRC_IP.values[rep], df.DST_IP.values[rep]
    return pd.DataFrame({'t': t, 'len': Ln.explode().astype(np.int64).values,
                         'psrc': np.where(d == 1, src, dst), 'pdst': np.where(d == 1, dst, src)})


def aggregate_2tuple(p):
    """Packets of many 5-tuple records -> bidirectional 2-tuple flows with active/idle timeouts (go-flows semantics)."""
    a, b = p.psrc.values, p.pdst.values
    pair, _ = pd.factorize(np.where(a < b, a + '|' + b, b + '|' + a))
    order = np.lexsort((np.arange(len(p)), p.t.values, pair))      # stable: same-time packets keep their PPI order
    pair, t = pair[order], p.t.values[order]
    ln, psrc, pdst = p.len.values[order], a[order], b[order]
    newpair = np.r_[True, pair[1:] != pair[:-1]]
    gap = np.r_[0, np.diff(t)]
    cut = newpair | (gap > IDLE_US)
    # the active timeout depends on the flow start, so it needs a sequential pass inside each idle-separated segment
    seg_start = np.flatnonzero(cut)
    seg_end = np.r_[seg_start[1:], len(t)]
    long_seg = np.flatnonzero(t[seg_end - 1] - t[seg_start] > ACTIVE_US)
    for s in long_seg:
        start_t = t[seg_start[s]]
        for k in range(seg_start[s] + 1, seg_end[s]):
            if t[k] - start_t > ACTIVE_US:
                cut[k] = True
                start_t = t[k]
    fid = np.cumsum(cut) - 1
    fstart = np.flatnonzero(cut)
    pos = np.arange(len(t)) - fstart[fid]
    nflows = len(fstart)
    n_packets = np.bincount(fid, minlength=nflows)
    first_src = psrc[fstart]
    iat = np.where(pos == 0, 0, gap)
    dirn = np.where(psrc == first_src[fid], 1, -1)
    sel = pos < N
    L = np.zeros((nflows, N), dtype=np.int64); I = np.zeros_like(L); D = np.zeros_like(L)
    L[fid[sel], pos[sel]] = ln[sel]; I[fid[sel], pos[sel]] = iat[sel]; D[fid[sel], pos[sel]] = dirn[sel]
    meta = pd.DataFrame({'flow_start_us': t[fstart], 'src_ip': first_src, 'dst_ip': pdst[fstart], 'n_packets': n_packets})
    return meta, np.hstack([L, I, D])


def read_cesnet(path, nrows=None, chunksize=1_000_000):
    """CESNET-CC25 records (IP addresses and PPI columns) in chunks."""
    cols = ['SRC_IP', 'DST_IP', 'PPI_PKT_TIMES', 'PPI_PKT_LENGTHS', 'PPI_PKT_DIRECTIONS']
    head = pd.read_csv(path, nrows=0).columns
    name = {c: c.strip().split(' ', 1)[-1] for c in head}
    use = [c for c in head if name[c] in cols]
    for df in pd.read_csv(path, usecols=use, dtype=str, chunksize=chunksize, nrows=nrows, on_bad_lines='skip'):
        yield df.rename(columns=name)


def from_cesnet(cesnet_dir, out, benign_rows):
    """CESNET-CC25 -> per-packet dataset CSV: every botnet binary (directory botnet/<id>) and the benign files, each
    re-aggregated into 2-tuple flows; the family of a binary is given by CESNET_FAMILY."""
    jobs = [(f, os.path.basename(os.path.dirname(f)), True, None) for f in sorted(glob.glob(os.path.join(cesnet_dir, 'botnet', '*', '*.csv')))]
    jobs += [(os.path.join(cesnet_dir, 'benign', f'{s}.csv'), 'benign', False, benign_rows) for s in ('train', 'test')]
    if os.path.exists(out):
        os.remove(out)
    header = True
    for path, sub, is_bot, nrows in jobs:
        split = os.path.basename(path)[:-4]
        # bot timestamps have us resolution, benign ones are ms: floor the bot times to ms so the IAT resolution is no shortcut
        parts = [explode_ppi(df, floor_ms=is_bot) for df in read_cesnet(path, nrows)]
        p = pd.concat(parts, ignore_index=True)
        meta, X = aggregate_2tuple(p)
        cat = CESNET_FAMILY[sub] if is_bot else 'Benign'
        meta.insert(0, 'file', sub); meta.insert(1, 'split', split)
        meta['category'] = cat; meta['label'] = int(is_bot)
        block = pd.concat([meta, pd.DataFrame(X, columns=FEATURES)], axis=1)
        block.to_csv(out, mode='a', header=header, index=False)
        header = False
        print(f'cesnet {sub}/{split}: {len(p)} PPI packets -> {len(block)} 2-tuple flows', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', choices=['cic', 'tii', 'cesnet'])
    ap.add_argument('--flows', help='directory with the go-flows output <dataset>__<name>.csv')
    ap.add_argument('--cesnet-dir', help='CESNET csv directory with botnet/<id>/{train,test}.csv and benign/{train,test}.csv')
    ap.add_argument('--benign-rows', type=int, default=5_000_000, help='CESNET benign records read from the start of each file')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dedup', action='store_true',
                    help='drop rows whose 60 feature values (len, iat, dir) and label equal an earlier row (keeps the first)')
    ap.add_argument('--min-packets', type=int, default=0,
                    help='drop flows with fewer packets (n_packets, both directions; CESNET: packets with payload)')
    ap.add_argument('--skip-build', action='store_true',
                    help='do not rebuild --out, only apply --min-packets / --dedup to the existing file')
    a = ap.parse_args()
    if not a.skip_build:
        if a.dataset == 'cesnet':
            from_cesnet(a.cesnet_dir, a.out, a.benign_rows)
        else:
            from_goflows(a.dataset, a.flows, a.out)
    if a.min_packets or a.dedup:
        df = pd.read_csv(a.out, low_memory=False)
        n0 = len(df)
        if a.min_packets:
            df = df[df.n_packets >= a.min_packets]
            print(f'min-packets {a.min_packets}: removed {n0 - len(df)} of {n0} rows, {len(df)} left', flush=True)
        if a.dedup:
            dup = df.duplicated(FEATURES + ['label'])
            print(f'dedup: removed {int(dup.sum())} of {len(df)} rows, {int((~dup).sum())} left', flush=True)
            df = df[~dup]
        df.to_csv(a.out, index=False)
