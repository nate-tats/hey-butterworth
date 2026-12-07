# ml

Two files, one per stage, plus a test and an analysis script. Design and rationale: [`Butterworth.md`](../Butterworth.md).
Run from anywhere (`python ml/train.py`); manifest paths are resolved from the repo root.

| File | Stage | What's in it |
|---|---|---|
| `features.py` | **Spectrogram conversion + augmentation** | Front end (`logmel`: 16 kHz audio -> 40 log-mel bins every 10 ms, `StreamingFrontend`), manifest I/O, wake-phrase spans, waveform augmentation toward the ESP32 MEMS mic, SpecAugment, training batches (`BatchMaker`, `batches`), fixed val set (`eval_set`), spectrogram export |
| `train.py` | **CNN + training** | 1D temporal CNN (`build_model`, Keras), exact streaming inference (`StreamingButterworth`), training loop and val report |
| `baseline.py` | **Baseline** | Logistic regression on time-pooled log-mels, same data and val set as the CNN (numpy + scipy only) |
| `test_streaming.py` | test | Streaming front end and CNN match the batch/Keras versions exactly |
| `analyze_run.py` | analysis | Loss/accuracy/AUC curves (train vs val) and a text summary for a run |

`train.py` imports `features.py`, never the other way round. `train.py` also checks that the CNN's receptive field
(124 frames) and stride (24 frames) match the window `features.py` cuts, so the two can't drift apart.

## Commands

```
python ml/features.py selftest                     # pipeline smoke test on fake clips
python ml/features.py export --preview 4           # clean spectrograms -> dataset/spectrograms/
python ml/features.py spans                        # wake-phrase spans -> dataset/manifest_v2_spans.csv + review sheets
python ml/train.py                                 # train: 40 epochs x 200 batches of 128 -> runs/<time>/
python ml/train.py --epochs 2 --steps 20           # quick check
python ml/baseline.py                              # baseline: 100 batches of 128 -> runs/baseline-<time>/
python ml/test_streaming.py                        # needs TensorFlow
python ml/analyze_run.py [runs/<time> ...]         # curves -> runs/<time>/training_curves.png (default: latest run)
```

## Training (train.py)

Batches are augmented, class/domain balanced, and drawn from the train split only; val is a fixed, unaugmented crop
per val clip. Wake-phrase spans come from `manifest_v2_spans.csv` (see below), and wake clips longer than 1.03 s
are skipped as positives. Checkpoints keep the best val AUC; the learning rate halves after 3 epochs without
improvement, and training stops after `--patience` (8) epochs without improvement.

Each run writes `runs/<time>/` (ignored by git):

| File | Contents |
|---|---|
| `best.keras` | model with the best val AUC |
| `history.csv` | loss, AUC, accuracy per epoch (train and val) |
| `val_report.json` | at threshold 0.5: false-reject rate per wake domain and per real (mems) speaker, false-accept rate per class/domain and per generated phrase |
| `config.json` | all arguments, git commit, span stats, clip counts, parameter count |
| `training_curves.png` | written by `analyze_run.py`: loss, accuracy, AUC per epoch; best-val-AUC epoch and LR halvings marked |

| Flag | Default | Description |
|---|---|---|
| `--manifest` | `manifest_v2_spans.csv` if present, else `manifest_v2.csv` (`MANIFEST_VERSION` in `features.py`) | Manifest to train from |
| `--epochs` / `--steps` / `--batch` | 40 / 200 / 128 | Epochs, batches per epoch, batch size |
| `--lr` | `1e-3` | Adam learning rate |
| `--channels` | `64` | Conv channels C (64 -> ~65 K parameters) |
| `--patience` | `8` | Early stopping on val AUC |
| `--seed` | `0` | Seeds batches, augmentation EQ banks, val crops and weight init |
| `--workers` | `4` | Batches built in parallel (12 is ~20% faster on this machine; results are identical) |
| `--real-wake` | `-1` (all) | Keep at most N real (mems) wake clips per train speaker, seeded pick among clips short enough to be positives. `0` = generated wake only (its 9% batch share moves to generated wake, so wake stays 30%) |
| `--out` | `runs/<time>` | Run folder |

Memory: every clip is cached once as int16 (~1.3 GB for 27k clips) plus the mixing pools (~0.8 GB).
Still to do (doc section 7): threshold choice by false accepts per hour with `StreamingButterworth`.

## Results

### How much real wake data is needed? genonly-v2 / few4-v2-20261113-2352

Same settings and seed as full-v2, only the real wake clips in train change: `--real-wake 0` (generated wake only;
real speech and background negatives kept) and `--real-wake 4` (17 real clips: 4 each from vi, darrell, ji, seth,
1 from shr). Scored on the same v2 val set (`runs/few4-v2-20261113-2352/compare.json`).

| v2 val | genonly (0 real) | few4 (17 real) | full-v2 (196 real) |
|---|---|---|---|
| Best epoch (of run) | 2 (stopped at 10) | 10 (stopped at 18) | 26 (stopped at 34) |
| AUC, all val | 0.946 | 0.996 | 0.9996 |
| AUC, real wake vs all negatives | **0.827** | **0.990** | 0.999 |
| AUC, generated wake vs all negatives | 0.999 | 0.998 | 0.9998 |
| **Real wake missed, threshold set for 0.5% false accepts** | **88.9%** (t=0.92) | **17.8%** (t=0.96) | 3.3% (t=0.89) |
| Real wake missed, threshold set for 0.1% false accepts | 97.8% | 23.3% | 16.7% |
| At 0.5: real wake missed (n=90) | 63.3% | 6.7% | 1.1% |
| At 0.5: "hey butter" / "hi butterworth" false accepts | 10.7% / 23.7% | 12.3% / 16.0% | 0.7% / 16.7% |

- Generated wake alone does not carry over: the model finds held-out generated "hey Butterworth" almost perfectly
  but scores most real clips near 0. Val AUC peaked at epoch 2 and drifted down as it fit the TTS voices further.
  The EQ, reverb and noise augmentation toward the MEMS mic was on, so channel augmentation alone doesn't close the gap.
- 17 real clips from 5 voices close most of it (real AUC 0.83 -> 0.99), close to the v1 model's level with 111 real
  clips (10% missed at 0.5% FA there, on a slightly smaller val set). Going to 196 clips still cuts misses at 0.5% FA
  by about 5x.
- The near-miss phrases ("hey butter") are harder with less real wake data.
- One seed each, real val is 90 clips from mostly one voice (nat), and checkpoints are picked on val AUC that
  includes those clips: indicative only.

### full-v2-20261111-1544 (manifest v2: +81 darrell and +4 seth wake clips in train)

`python ml/train.py --workers 12 --manifest dataset/manifest_v2_spans.csv`, same settings as the first full run.
Early stopping ended it at epoch 34; `best.keras` is epoch 26 (val AUC 0.9996). 26 wake clips are over the 1.03 s
limit (15 of them darrell, who speaks slowly) and are not used as positives.

Both models scored on the same fixed v2 val set (`compare.json` in the run folder). The val crops of the `nat`
clips shift slightly with the extra rows, so the old model's numbers here differ a little from its own run report.

| v2 val | full-20261109-1509 (v1) | full-v2-20261111-1544 |
|---|---|---|
| AUC, all val | 0.9968 | 0.9996 |
| AUC, real wake vs all negatives | 0.9902 | 0.9991 |
| **Real wake missed, threshold set for 0.5% false accepts** | **10.0%** (t=0.58) | **3.3%** (t=0.89) |
| Real wake missed, threshold set for 0.1% false accepts | 35.6% (t=0.92) | 16.7% (t=0.99) |
| At 0.5: real wake missed (n=90) | 8.9% | 1.1% |
| At 0.5: "hi butterworth" false accepts (n=300) | 4.7% | 16.7% |
| At 0.5: sp/mems false accepts (n=156) | 0% | 4.5% |

On the v1 val subset alone the picture is the same (real wake missed at 0.5% false accepts: 13.1% -> 4.9%).
The new model separates real wake clips from everything else much better, but its scores sit higher overall, so 0.5 is
now too low a threshold: "hi butterworth" is the main false accept. Pick the threshold by false accepts per hour, not 0.5.
This is one seed per model, and the real val set is 90 clips from mostly one voice, so treat the differences as
indicative.

Logistic-regression baseline (`log_regression_baseline.py`, manifest v2, `runs/baseline-v2-b100`; 400 batches gives
the same numbers) on the same val set: val AUC 0.894, real wake vs negatives AUC 0.707. At 0.5 it misses 61% of
real wake clips but none of the generated ones, and it fires on 93% of "hi butterworth" and 62% of all generated
near-miss phrases. At 0.5% false accepts it misses every real wake clip. Train and val AUC are equal (0.89), so it
underfits: time-pooled spectra can't separate "hey" from "hi" in front of "Butterworth", and they mostly pick up
what generated speech sounds like rather than the phrase.

### full-20261109-1509 (first full run)

`python ml/train.py --workers 12`: defaults (40 epochs x 200 batches of 128, lr 1e-3, C=64, seed 0) on
`manifest_v1_spans.csv` (spans after review: median 0.62 s, 11 wake clips over the 1.03 s limit), commit `9ee6f77`
plus the uncommitted span files. CPU only (16 cores, WSL2), about 45 minutes.

- Early stopping ended it at epoch 38 of 40. `best.keras` is epoch 30: **val AUC 0.9942**, val accuracy 0.992,
  val loss 0.028 (train: AUC 0.9991, loss 0.024).
- Val metrics swung widely until about epoch 20 and settled as the learning rate was halved (epochs 12, 20, 26, 34, 37).
  Train and val loss end close together: no sign of overfitting.

Val report at threshold 0.5, against the 2-epoch `test-run` (before spans):

| | full run | test-run |
|---|---|---|
| False reject, ww/generated (n=200) | 1.0% | 4.5% |
| **False reject, ww/mems: real voices on the ESP32 mic (n=61)** | **18.0%** | 50% (n=2) |
| False accept, sp/generated: near-miss phrases (n=950) | 1.7% | 29.3% |
| False accept, sp/public (n=2297) | 0.6% | 15.3% |
| False accept, sp/mems and all bg | 0% | up to 5.8% |
| Worst phrase: "hi butterworth" (n=300) | 4.7% | 58.3% |

The weak point is real wake clips: 18% are missed at threshold 0.5, against 1% of generated ones, so the model doesn't
yet carry over well to the real mic and voices. False accepts are close to zero everywhere, so there is room to lower
the threshold; choose it by false accepts per hour with `StreamingButterworth` (above). More wake recordings on
the ESP32 mic would help most, since only about 170 of the 2,372 wake clips are real.

## Baseline (baseline.py)

A reference point for the CNN. It uses the same manifest, spans, augmenter, `BatchMaker` and `eval_set` as `train.py`
(same `--seed` gives the same batches and val crops), so its numbers compare directly with the CNN's.

- **Features:** each (124, 40) window is pooled over time into the mean, std and max of each mel bin (120 numbers).
  Word order is discarded.
- **Model:** standardise, then logistic regression with L2 (`--l2`, default 1e-3), fitted by L-BFGS. 121 parameters.
- **Training data:** `--batches` x `--batch` augmented examples (default 100 x 128), built up front.
- **Output:** `runs/baseline-<time>/` with `model.npz` (`w`, `b`, `mu`, `sd`), `val_report.json` (same format as the
  CNN's, including `false_accept_by_phrase`) and `config.json`. There is no loader or inference script yet.

Results (seed 0, threshold 0.5, 5,229 val clips). The train split has 21,851 clips; 11 wake clips over 1.03 s are skipped.

| | 100 batches (12.8 K examples) | 400 batches (51.2 K examples) |
|---|---|---|
| train AUC / acc | 0.890 / 0.828 | 0.887 / 0.827 |
| **val AUC** / acc | **0.898** / 0.782 | **0.894** / 0.771 |

| Val group (n) | 100 batches | 400 batches |
|---|---|---|
| false reject `ww/generated` (200) | 0.015 | 0.020 |
| false reject `ww/mems` (61) | 0.689 | 0.689 |
| false accept `sp/generated` (950) | 0.499 | 0.501 |
| false accept `sp/public` (2297) | 0.262 | 0.284 |
| false accept `sp/mems` (156) | 0.058 | 0.077 |
| false accept `bg/mems` (497) | 0.016 | 0.014 |
| false accept `bg/phone` (1064) | 0.001 | 0.004 |
| false accept `bg/public` (4) | 0.000 | 0.000 |

Reading it:
- Val AUC is about 0.90 and matches train AUC, so the model is limited by what it can express, not overfitting.
  Four times the data changed nothing (0.898 vs 0.894 is noise).
- It separates speech from background (bg false accepts near 0) but not the wake phrase from other speech:
  about half of the generated near-miss negatives (`hey butter`, `hi butterworth`, ...) fire, and a quarter of public speech.
- Real MEMS wake clips are missed 69% of the time while MEMS speech and background are rarely accepted, so MEMS
  scores are low overall. This points to a domain/level mismatch (EQ toward the MEMS mic, placeholder noise floor).
  n=61, so one clip is about 1.6 points.
- Val accuracy is lower than AUC suggests because val is about 5% wake while training batches are about 30%, so a
  fixed 0.5 threshold over-fires on val.

### Baseline vs CNN v1 vs CNN v2 (threshold 0.5)

The baseline (100 batches) and v1 columns are each run's own report on the v1 val set. The v2 column is from the v2
comparison above, on the v2 val set (more real wake clips, `nat` crops shifted slightly), so the rows are close
but not identical. The baseline has not been rerun on v2 (the audio isn't on this machine). `n/a` = not reported.

| | baseline | CNN v1 (`full-20261109-1509`) | CNN v2 (`full-v2-20261111-1544`) |
|---|---|---|---|
| val AUC | 0.898 | 0.994 | 0.9996 |
| real wake missed (`ww/mems`) | 68.9% (n=61) | 18.0% (n=61) | 1.1% (n=90, v2 val) |
| false reject `ww/generated` (200) | 1.5% | 1.0% | n/a |
| false accept `sp/generated` (950) | 49.9% | 1.7% | n/a |
| false accept `sp/public` (2297) | 26.2% | 0.6% | n/a |
| false accept `sp/mems` (156) | 5.8% | 0% | 4.5% |
| false accept "hi butterworth" (300) | 87.0% | 4.7% | 16.7% |

The baseline-to-CNN gap is largest on the near-miss phrases, which is the temporal structure the pooled features
throw away. v1 to v2 trades a few points of false accepts on "hi butterworth" and `sp/mems` at 0.5 for far fewer
missed real wake clips; the v2 scores sit higher, so its threshold needs raising (see the v2 results above).
