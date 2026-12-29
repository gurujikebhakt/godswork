# Myocardial infarction classification with ECG signals and reports

Two independent models predict whether a PTB-XL record carries a myocardial infarction (MI) annotation or a normal ECG annotation. One reads 12-lead waveforms. The other reads the written ECG interpretation.

**Research exercise only.** A normal tracing does not establish overall health. An MI annotation does not establish an acute event. Neither model is intended for diagnosis or triage.

## Results on held-out patients

| Input | Train | Test | ROC AUC | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Written reports | 11,640 | 1,465 | 0.978 | 90.4% | 92.0% |
| ECG CNN–RNN | 11,641 | 1,466 | 0.951 | 73.1% | 97.1% |

Sensitivity and specificity use a fixed score threshold of 0.5. Scores are uncalibrated. The ECG model missed 148 of 550 MI records and flagged 27 of 916 normal ECGs. Reports can explicitly mention the diagnosis and share wording with the labels. The two evaluations use different sample sizes and cannot establish which input is clinically better.

### Full ECG evaluation

Of 21,799 PTB-XL records, 14,565 met the binary label criteria. The best of 20 epochs reached 0.959 validation ROC AUC on 1,458 records. Reloading the saved weights reproduced these test counts.

| Dataset label | Predicted normal | Predicted MI |
| --- | ---: | ---: |
| Normal | 889 | 27 |
| MI | 148 | 402 |

## Reproduce the experiment

Use Python 3.12 in a fresh environment. Run each command from the repository root. The first run downloads public data to `work/` and requires internet access.

```sh
python -m pip install -r requirements.txt
python checks.py
python train.py reports
python train.py --full
python predict.py 0
```

The two training commands write `reports.npz` and `ecg.npz` locally. The final command reloads them and scores the same held-out record twice. The full run downloads thousands of files. For a small pilot, omit `--full`. Either run replaces the local ECG weights. Keep the cache and weights out of commits.

## Offline tests

Once both weights are in the repository root, run `python -B test_offline.py`. The [four tests](test_offline.py) use synthetic inputs and block the dataset downloader. They check repeatable predictions, text normalization, blank reports and incomplete waveforms. For a fresh clone without weights, run `python checks.py` to verify the gradients and text features.

## What the code learns

* **Waveforms** — [train.py](train.py) standardizes each 100 Hz ECG, applies 24 shared 1D filters across all leads, then uses ReLU and average pooling. A 16-unit tanh RNN processes 49 time steps. Mean hidden states feed a sigmoid output. Training uses backpropagation through time and Adam. [checks.py](checks.py) checks the gradients numerically.
* **Reports** — Logistic regression uses hashed character sequences of length 3–5. Case and whitespace are normalized. Reports shorter than three characters are skipped. No English translation is required.
* **Labels** — [dataset.py](dataset.py) maps positive-likelihood SCP codes to diagnostic classes. Class 0 requires NORM alone. Class 1 requires MI without NORM and can include other findings. Other records are excluded.
* **Evaluation** — Folds 1–8 train, fold 9 selects the epoch by ROC AUC and fold 10 tests. A check guards against patient overlap. The full run uses all eligible records in each fold with seed 42.

