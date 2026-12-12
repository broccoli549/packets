# Packet-based Botnet Detection in an Adversarial Environment

Code and adversarial samples of the paper *Packet-based Botnet Detection in an Adversarial Environment*.

A Random Forest botnet detector (RF_BD) uses only the length, inter-arrival time (IAT) and direction of the first 20
packets of a flow (2-tuple flow key: the pair of IP addresses). Three attacks (HopSkipJump, PGD, mimicry) pad and delay
the bot's packets to evade it in a black-box transfer setting: the attacker trains its own substitute models on its
own data and never queries the defender's model. As a defense, an evasion detector is trained on adversarial samples
that the defender generates from its own data; it forms a cascade with RF_BD (a flow is reported as bot if either
model classifies it as bot).

## Contents

```
LICENSE                       terms of use (review and verification of the paper only)
code/
  go-flows_ipsec_2tuple.json  go-flows configuration: per-packet length, IAT and direction of 2-tuple flows
  make_packet_csvs.py         builds the per-packet dataset CSVs (Section 4.1)
  baseline_packets.py         detection of clean bot flows after k = 1..20 packets, per feature set (4.2, 5.1)
  stages_packets.py           data split, RF_A / RF_BD, the three attacks with the bot check, the defender's
                              samples, evasion detectors and cascades (4.3, 4.4, 5.2-5.5)
  baselines.py                evasion detectors trained on one, two or three attacks, baseline detectors (GBDT,
                              monotone GBDT, GROOT, NetBeacon-style), randomly placed changes and benign jitter /
                              padding (4.4-4.6, 5.3-5.8)
  attacks_importance.py       permutation importance of the feature groups (4.7, 5.7)
cic/ tii/ cesnet/
  adv_samples/<ds>_attacks_<attack>_{A,D}.csv   adversarial samples of the paper (A: attacker, D: defender)
  adv_samples/<ds>_attacks_options.json         options of the run that generated them
```

All scripts are run from the `code` directory. They read `../<ds>/dataset/<ds>_packets.csv` and write their results to
`../<ds>/results/` (`<ds>`: `cic`, `tii` or `cesnet`). Every script describes its inputs, outputs and options in its
docstring (`python <script> --help`).

## Installation

Python 3.10 or newer:

```
pip install -r requirements.txt
```

GROOT (`groot-trees`) is only needed for the GROOT baseline in `baselines.py`. With NumPy 2, the line
`from numpy.lib.function_base import iterable` in `groot/model.py` of the installed package has to be replaced by
`from numpy import iterable`.

## Datasets

The three datasets are public and have to be downloaded from their authors:

- **CIC-IDS2017** (Sharafaldin et al., ICISSP 2018): the PCAPs of all five days; botnet: Ares (Friday).
- **TII-SSRC-23** (Herzalla et al., IEEE Access 2023): the PCAPs under `benign/` and `malicious/mirai-botnet/`.
- **CESNET-CC25** (Oškera et al., CNSM 2025): the flow records with per-packet information (PPI), directory with
  `botnet/<id>/{train,test}.csv` and `benign/{train,test}.csv`.

## Reproducing the results

1. **Per-packet datasets.** For CIC-IDS2017 and TII-SSRC-23, extract the flows from every PCAP with
   [go-flows](https://github.com/CN-TU/go-flows) and write them to `<flows dir>/<ds>__<name>.csv`. `<name>` is the day
   for CIC-IDS2017 (e.g. `cic__Friday.csv`) and the path of the PCAP below the dataset directory, with `/` replaced by
   `_`, for TII-SSRC-23 (e.g. `tii__malicious_mirai-botnet_mirai_ddos_ack.csv`; the label is taken from this name).
   ```
   go-flows run features go-flows_ipsec_2tuple.json export csv <flows dir>/cic__Friday.csv source libpcap Friday-WorkingHours.pcap
   python make_packet_csvs.py cic --flows <flows dir> --out ../cic/dataset/cic_packets.csv --min-packets 3 --dedup
   python make_packet_csvs.py tii --flows <flows dir> --out ../tii/dataset/tii_packets.csv --min-packets 3 --dedup
   python make_packet_csvs.py cesnet --cesnet-dir <CESNET-CC25 dir> --out ../cesnet/dataset/cesnet_packets.csv --min-packets 3 --dedup
   ```
   For CESNET-CC25, the first 5,000,000 benign records of each benign file are read (`--benign-rows`);
   `stages_packets.py` then keeps a random sample of 1,000,000 benign flows.

2. **Clean bot flows** (Section 5.1): `python baseline_packets.py cic tii cesnet`

3. **Attacks and evasion detectors.** Generates the adversarial samples of the attacker and the defender and evaluates
   the evasion detectors. HSJ is by far the slowest attack (hours to days on CESNET-CC25, depending on `--workers`).
   ```
   python stages_packets.py --dataset cic --name cic_attacks
   python stages_packets.py --dataset tii --name tii_attacks
   python stages_packets.py --dataset cesnet --name cesnet_attacks
   ```
   This step can be skipped: the adversarial samples of the paper are included in `<ds>/adv_samples/`, and the next
   two steps use them directly.

4. **Cascades, baseline detectors and sanity checks** (Sections 5.3-5.8):
   `python baselines.py --dataset <ds>` for each dataset; output `../<ds>/results/<ds>_attacks_baselines.csv`.

5. **Feature importance** (Section 5.7): `python attacks_importance.py cic tii cesnet`

All random choices are seeded (`--seed 42`). With the same dataset CSVs, steps 4 and 5 reproduce the numbers of the
paper from the included adversarial samples.

## Adversarial samples

One row per sample: `row` (row index of the flow in `<ds>_packets.csv`), `step` (the forward packets among the first
`step` packets were manipulated), `start` (result of the attack: 0 = not attacked because the attacked model already
classifies the flow as benign, 1 or 2 = adversarial sample found, 3 or 4 = none found, flow unchanged), `rounded_up`
(1 if a value was rounded up instead of to the nearest value) and the 60 features `len_1..20`, `iat_1..20` (in
microseconds) and `dir_1..20`. `A` files: the attacker's samples (from its test data, against its own models; used for
all evaluations). `D` files: the defender's samples (from its test data, against its own models; used only to train
the evasion detectors).

## License

All rights reserved. The code and the adversarial samples are published only so that the experiments and results
of the paper can be reviewed and verified; any other use, modification or redistribution requires the authors'
prior written permission. See [LICENSE](LICENSE).
