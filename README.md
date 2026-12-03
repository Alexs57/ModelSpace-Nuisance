# ModelSpace-Nuisance

Code for the AAAI 2027 paper *When Does Model Space Strip Nuisance
Information? A Feasibility Theory and Closed-Form Mechanisms for Fault
Diagnosis*.

Each vibration window is mapped to the coefficients of a small
autoregressive model fitted in closed form (the chart). Healthy windows
recorded at several operating conditions and on several machines give one
centroid per condition. The detector whitens by the within-condition
healthy covariance and scores a window by its distance to the nearest
centroid. It uses no fault labels and has no training loop. Typing compares
outer- and inner-race anchor energies in the envelope order spectrum, which
requires the bearing geometry and a measured shaft speed.

## Setup

Python 3.10 or later:

    pip install -r requirements.txt

The method needs only numpy, scipy and scikit-learn. The commented packages
in `requirements.txt` are for the deep and foundation-model baselines.

## Usage

    from src.pipeline import chart, OrbitDetector, unit_threshold

    X = chart(Y)        # Y: (n_windows, n_samples), 64 kHz vibration
    det = OrbitDetector().fit(X[healthy], cond[healthy])
    tau = unit_threshold(X[healthy], cond[healthy], unit[healthy], alpha=0.05)
    alarm = det.score(X_new) > tau

`cond` is the operating condition and `unit` the machine of each healthy
window. Neither is needed to score new windows. Typing one bearing from its
records and measured speeds:

    from src.pipeline import order_spectrum, type_fault

    label, margin = type_fault([order_spectrum(x, rpm) for x, rpm in records])

The resonance band, AR orders and anchor frequencies in `src/pipeline.py`
and `src/anchors.py` are the Paderborn settings. Other machines need their
own.

## Data

The datasets are public and not included. Place them under `data/` or set
the environment variable.

| Dataset | Source | Layout | Variable |
|---|---|---|---|
| Paderborn | KAT Bearing DataCenter, Paderborn University | `data/paderborn/K001/N15_M07_F10_K001_1.mat` | `PADERBORN_ROOT` |
| CWRU | Case Western Reserve University Bearing Data Center | `data/cwru/97.mat` | `CWRU_ROOT` |
| XJTU-SY | Wang et al., IEEE Trans. Reliability, 2020 | `data/xjtu-sy/35Hz12kN/Bearing1_1/1.csv` | `XJTU_ROOT` |
| MCC5-THU motor | Chen et al., Data in Brief 65, 2026 | `data/motor/sample/*.csv` | `MOTOR_DATA_ROOT` |

The loaders cache arrays next to the data on first use.

## Reproducing the paper

    python experiments/exp01_synthetic_feasibility.py

needs no download, takes about 40 s on one CPU and writes
`results/exp01_synthetic.json`. Each other script reads one dataset and
writes its own JSON to `results/`; the files from our runs are included.

| Result | Scripts |
|---|---|
| Synthetic regimes R1-R4 | exp01 |
| Paderborn detection, classical baselines, ablations, design-space matrix | exp06, exp06b, exp14, exp15, exp16, exp20, exp20b, exp20c |
| Deep, domain-adversarial and foundation-model baselines | exp09, exp11, exp12, exp12b, exp23, exp24, exp25, exp32 |
| Cost and sample efficiency | exp06c, exp13, exp13b |
| Window length | exp35 |
| Held-out condition, joint unit and condition hold-out | exp26, exp34 |
| Typing, class-direction diagnostic, abstention | exp02, exp02b, exp03, exp03b, exp04, exp04b, exp05, exp22 |
| CWRU | exp10 |
| MCC5-THU motor | exp27, exp28, exp28b, exp28c, exp29, exp29b, exp29c, exp30, exp31 |
| Calibration audit and alarm thresholds | exp07, exp08, exp21, exp21b |
| Monte Carlo checks of the detection law and the unit-count bound | exp19, exp33, exp33b |
| XJTU-SY run-to-failure | exp18, exp18b, exp18c |
| Additive-noise stress test | exp17 |

## Prediction record

Each script opens with the predictions written before it was run.
`results/experiment_ledger.tsv` lists every prediction with its outcome
(confirmed, partial, failed or na), the evidence and the result file.
Failed predictions are kept. The headers are left as written at the time,
so proposition and table numbers in them refer to drafts of the paper.

## Citation

    @inproceedings{chen2027modelspace,
      title     = {When Does Model Space Strip Nuisance Information? A Feasibility
                   Theory and Closed-Form Mechanisms for Fault Diagnosis},
      author    = {Chen, Ao and Zhang, Zi and Chen, Pengpeng},
      booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
      year      = {2027}
    }
