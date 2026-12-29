# Myocardial infarction classification with ECG signals and reports

Two independent models predict whether a PTB-XL record carries a myocardial infarction (MI) annotation or a normal ECG annotation. One reads 12-lead waveforms. The other reads the written ECG interpretation.

**Research exercise only.** A normal tracing does not establish overall health. An MI annotation does not establish an acute event. Neither model is intended for diagnosis or triage.

## Results on held-out patients

| Input | Train | Test | ROC AUC | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Written reports | 11,640 | 1,465 | 0.978 | 90.4% | 92.0% |
| ECG pilot | 256 | 64 | 0.940 | 91.3% | 68.3% |

Sensitivity and specificity use a fixed score threshold of 0.5. Scores are uncalibrated. The ECG pilot detected 21 of 23 MI records and incorrectly flagged 13 of 41 normal records. Its small test set makes these estimates uncertain. Reports can explicitly mention the diagnosis and share wording with the labels. The two evaluations use different sample sizes and cannot establish which input is clinically better.

## Reproduce the experiment

Use Python 3.12 in a fresh environment. Run each command from the repository root. The first run downloads public data to `work/` and requires internet access.

```sh
python -m pip install -r requirements.txt
python checks.py
python train.py reports
python dataset.py
python train.py
python predict.py 0
```

The two training commands write `reports.npz` and `ecg.npz` locally. The final command reloads them and scores the same held-out record twice. Use `python train.py --full` to train on all eligible waveforms instead of the pilot. This downloads thousands of files and replaces the local ECG weights. Keep the cache and weights out of commits.

## What the code learns

* **Waveforms** — [train.py](train.py) standardizes each 100 Hz ECG, applies 24 shared 1D filters across all leads, then uses ReLU and average pooling. A 16-unit tanh RNN processes 49 time steps. Mean hidden states feed a sigmoid output. Training uses backpropagation through time and Adam. [checks.py](checks.py) checks the gradients numerically.
* **Reports** — Logistic regression uses hashed character sequences of length 3–5. Case and whitespace are normalized. Reports shorter than three characters are skipped. No English translation is required.
* **Labels** — [dataset.py](dataset.py) maps positive-likelihood SCP codes to diagnostic classes. Class 0 requires NORM alone. Class 1 requires MI without NORM and can include other findings. Other records are excluded.
* **Evaluation** — Folds 1–8 train, fold 9 selects the epoch by ROC AUC and fold 10 tests. A check guards against patient overlap. The pilot takes 256, 64 and 64 randomly shuffled records respectively with seed 42.

## Sources and history

Data from Wagner et al., [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) via PhysioNet, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code filters and transforms records locally. See the [PTB-XL benchmark project](https://github.com/helme/ecg_ptbxl_benchmarking) for related work. This NumPy implementation uses a narrower binary task.

The models above are new additions. The following material belongs to the earlier college repository.

<details>
<summary>Earlier project and beginner exercise</summary>

### Comparing numbers

Migrated here after I lost access to my college email upon graduation and could no longer access the original project. The Heart monitor file is an unfinished syntax sketch.

### Python exercise

Compare two integers and handle ties explicitly. Save the example as `exercise.py` and run `python exercise.py` with Python 3.8 or later.

```python
def compare(a, b):
    if a == b:
        return 'Equal'
    return 'First is larger' if a > b else 'Second is larger'

assert compare(5, 5) == 'Equal'
assert compare(1, 2) == 'Second is larger'
print(compare(9, 4))
```

Expected output is `First is larger`.

</details>
