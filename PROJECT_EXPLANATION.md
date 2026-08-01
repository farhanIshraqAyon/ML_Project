# Decoding Student Mental States — Full Project Explanation

A multimodal machine-learning pipeline that predicts a student's daily stress
state from passive smartphone sensor data, and tests whether combining
sensing modalities beats any single modality on its own.

This document explains everything in the project end-to-end: the research
question, the dataset, every processing step, every modeling choice, the
actual results produced, and what they mean. It exists so you can write the
term paper / presentation in your own words without having to re-derive
anything from the notebooks.

---

## 1. Research Question

> Can a student's self-reported daily mental state (stress) be predicted from
> passively collected smartphone sensor data — and does *fusing* sensing
> modalities beat any single modality on its own?

**Hypothesis (H1):** A fused feature set spanning all sensing modalities
outperforms any single modality at classifying daily stress state.

The project doesn't just test this once — it tests it under **two different
evaluation protocols** (explained in Section 6), and the two protocols give
**different answers**. That disagreement is the central finding of the
project, not a side note.

---

## 2. Dataset

- **Source:** [StudentLife](https://studentlife.cs.dartmouth.edu/) (Dartmouth
  College, 2013) — a landmark mobile-sensing study. 49 undergraduates carried
  instrumented Android phones for a 10-week academic term. The phones passively
  logged sensor streams, and students periodically answered short
  "Ecological Momentary Assessment" (EMA) survey prompts about mood/stress.
- **Access path used:** the Kaggle mirror `dartweichen/student-life`,
  downloaded via `kagglehub`.
- **Unit of analysis:** one row = one **student-day**, i.e. the pair
  `(uid, date)`. All raw sensor events for a student on a given calendar day
  are aggregated down into a single row of daily summary features.
- **Final cleaned sample:** **1,216 student-days across 48 students**
  (one participant's data didn't survive cleaning), median **25 days per
  student**, range 3–64 days. 29 raw columns before modality splitting, 25
  of which become model features (`D: Fused`).

### 2.1 Two notebooks, two roles

| Notebook | Role |
|---|---|
| `correlation_analysis.ipynb` | Earlier/exploratory notebook. Builds the daily behavior×mood/stress table from raw sensor + EMA files and runs a first-pass correlation study, including a **partial-correlation** analysis. |
| `student_mental_states_pipeline.ipynb` | The full, final pipeline: data loading → cleaning → EDA → modality splitting → 4-model × 4-modality benchmark → evaluation → feature importance → conclusion. This is the notebook the paper/presentation should be based on. |

---

## 3. Data Loading (3-tier loader)

The main pipeline notebook is built to run "out of the box" regardless of
what's available on the machine, via a loader that tries, in order:

1. **Cached feature table** — `student_daily_features.csv` next to the
   notebook (built once, then reused so later runs are instant). This is what
   actually ran for the results in this document — `DATA_SOURCE = "REAL
   (cached feature table)"`.
2. **Raw StudentLife dataset** — auto-discovered in the local `kagglehub`
   cache, or downloaded fresh if credentials are available. Features are
   engineered from scratch in this path.
3. **Synthetic fallback** — a generated DataFrame with the *identical*
   schema, calibrated to the real data's effect sizes, so the pipeline still
   executes even with no internet/dataset access. It is never presented as a
   real finding — `DATA_SOURCE` always records which tier actually ran.

### 3.1 Two real data-quality bugs that were caught and fixed

- **`gps_*.csv` has a trailing comma**, giving it a spurious 11th unnamed
  column. Pandas' default behavior silently treats the first real column as
  an index and shifts every other column left by one — so "latitude" reads
  as "longitude" and derived distances collapse toward zero variance.
  Fix: `index_col=False` when reading these files. (Demonstrated explicitly
  in `correlation_analysis.ipynb` cell 11 — before/after comparison shows the
  column misalignment.)
- **Column headers are space-padded** (e.g. `" activity inference"`), so
  headers are stripped on load everywhere.
- **Zero-fill policy:** for event-based sensors (calls, SMS, conversations,
  Bluetooth), a day with no logged events is filled with `0`, because an
  absent day genuinely means *no event occurred*, not *missing data*. This is
  an explicit, justified design decision, not a default `fillna(0)`.

---

## 4. Feature Engineering

Each raw sensor stream is reduced to **one row per calendar day** per
student:

- `activity` inference → activity sample counts, active ratio (fraction of
  samples classified as "active" vs. stationary).
- `dark` (screen-off/dark bouts) → total dark minutes, bout count, longest
  bout — used as a **sleep/rest proxy**.
- `phonecharge` (overnight charging episodes) → minutes, count, longest bout
  — another rest/routine proxy.
- `conversation` → total minutes, count of conversation episodes.
- `phonelock` → minutes locked, count, longest locked bout.
- `gps` → daily distance traveled (km), number of GPS fixes, lat/long
  standard deviation (spread of locations visited).
- `bluetooth` → scan count, unique devices seen (co-location proxy for "how
  many people were nearby").
- `wifi` → location entropy / diversity, indoor ratio.
- `sms`, `call_log` → counts, call duration.

---

## 5. Target Variable — Daily Stress Class

This is the trickiest and most important preprocessing decision in the
project, and it directly affects how believable the results are, so it's
worth explaining carefully.

The EMA `Stress` prompt records a `level` field 1–5, but **the raw code is
not a stress axis** — it's just an arbitrary option order:

| raw `level` | option text | actual severity rank |
|---|---|---|
| 5 | Feeling great | 0 (least stressed) |
| 4 | Feeling good | 1 |
| 1 | A little stressed | 2 |
| 2 | Definitely stressed | 3 |
| 3 | Stressed out | 4 (most stressed) |

Treating the raw code `1–5` as ordinal (as a careless pipeline might) would
scramble the target completely — "feeling great" (`5`) would rank as *more*
stressed than "stressed out" (`3`).

**Fix:** remap raw codes to a monotonic `0–4` severity scale
(`{5:0, 4:1, 1:2, 2:3, 3:4}`), average all of a student's EMA responses within
a day to get one severity value per student-day, then bin into 3 ordered
classes:

| class | daily mean severity |
|---|---|
| **Low** | ≤ 1.0 |
| **Moderate** | 1.0 – 2.5 |
| **High** | > 2.5 |

**Leakage guard:** the self-reported EMA `Sleep` field is deliberately
*excluded* from the Physiological modality (Section 7), because it's a
self-report collected alongside the self-reported stress label — using it as
a feature would leak shared method variance (i.e., "how honestly/carefully
did this person answer surveys today") into the target.

### 5.1 Class balance (measured)

- Majority class: **Moderate, 50.6%** of student-days.
- Imbalance ratio: **2.53 : 1** (majority vs. minority).
- Consequence: **accuracy alone is a misleading metric** here — a model that
  always predicts "Moderate" scores 50.6% accuracy for zero learning. This is
  exactly why the whole benchmark reports **macro-F1** as the headline
  metric (it weights Low/Moderate/High equally, so it can't be gamed by
  majority-class guessing).

---

## 6. Modality Blocks

The research design groups engineered features into four blocks, each
representing one "arm" of the fusion hypothesis:

| Block | Construct | Features (n) | Source streams |
|---|---|---|---|
| **A — Physiological (proxy)** | Sleep/rest & physical exertion | 8 | `active_ratio`, `activity_samples`, `dark_minutes`, `dark_count`, `dark_longest_min`, `phonecharge_minutes`, `phonecharge_count`, `phonecharge_longest_min` |
| **B — Behavioral** | Communication & device interaction | 8 | `conversation_minutes`, `conversation_count`, `phonelock_minutes`, `phonelock_count`, `phonelock_longest_min`, plus SMS/call features |
| **C — Environmental** | Mobility & ambient social context | 9 | `gps_distance_km`, `gps_points`, `gps_lat_std`, `gps_lon_std`, `bluetooth_scans`, `bluetooth_unique_devices`, `wifi_location_entropy`, `indoor_ratio`, etc. |
| **D — Fused** | All of the above | 25 | A ∪ B ∪ C |

**Important honesty note baked into the design:** StudentLife is a
*smartphone*-sensing study — it has **no true physiological channel** (no
heart rate, no EDA/skin conductance, no temperature sensor). Rather than
silently dropping "Modality A" or inventing a fake sensor, it's explicitly
defined as a **physiological *proxy*** built from sleep/rest and activity
signals the phone actually can observe. This caveat should be stated clearly
in the paper's Dataset/Limitations section — it's a genuine limitation of the
dataset, not of the pipeline.

**Leakage guard (asserted in code, not just assumed):** `stress_severity`
(the value the label is derived from) and `stress_responses` (how many
prompts a student answered) are excluded from **every** block.

---

## 7. Evaluation Protocols — Why Two, Not One

This is the methodological centerpiece of the project.

Rows are **repeated measures**: 48 students each contribute ~25 days of data.
If you naively do a single stratified random train/test split, **the same
student ends up on both sides of the split**. A model can then score well
just by recognizing an individual's habitual routine/baseline ("this
particular phone is always heavily used around midday") rather than learning
anything general about stress. That's a subtle form of data leakage that a
plain accuracy number would never reveal.

So every (model, modality) combination is evaluated **twice**, under two
different protocols:

| Protocol | Split mechanism | Question it answers |
|---|---|---|
| **Record-wise** | `train_test_split(..., stratify=y)` + `StratifiedKFold` | *Can we infer today's state for a student we already have history on?* (a **personalized** model) |
| **Subject-wise** | `GroupShuffleSplit(groups=uid)` + `StratifiedGroupKFold` | *Does this generalize to a brand-new student the model has never seen?* (a **deployable** model) |

Measured split sizes:
- **Record-wise:** 912 train / 304 test rows. **45 of 48 students appear on
  both sides** — this is leakage *by construction*, which is exactly the
  point: it's measuring the "have prior history on this person" scenario.
- **Subject-wise:** 994 train / 222 test rows, **36 train students / 12 test
  students, 0 students appearing on both sides.**

Scaling (`StandardScaler`) is applied **inside a scikit-learn `Pipeline`**,
so it's fit only on training folds and never sees validation/test data in
either protocol — this prevents a second, more common form of leakage
(feature scaling leakage).

Random seed `42` is used throughout (splits, CV shuffling, every estimator)
for reproducibility.

---

## 8. Models

Four classical classifiers, chosen for genuinely different inductive biases
(not just "let's try a bunch of things"):

| Model | Why it's included |
|---|---|
| **Logistic Regression** (L2-regularized) | Interpretable linear baseline |
| **SVM (RBF kernel)** | Can capture complex non-linear decision boundaries |
| **Random Forest** | Non-linear feature interactions + gives feature importances |
| **KNN (k=15)** | Fully non-parametric, purely distance-based benchmark |

**Class imbalance handling:** `class_weight="balanced"` (Random Forest uses
`balanced_subsample`) — this reweights the loss function, it does **not**
resample/duplicate/synthesize rows. KNN has no `class_weight` parameter, so
it uses distance-weighted voting instead; its comparatively weak
minority-class recall (see Section 9) is itself a reportable finding, not a
bug.

**Baseline:** a `DummyClassifier`, three strategies measured for reference:

| Baseline strategy | Accuracy | Macro-F1 |
|---|---|---|
| `most_frequent` (always predict Moderate) | **0.5066** | **0.2242** |
| `stratified` (random, matching class proportions) | 0.3980 | 0.3452 |
| `uniform` (uniform random) | 0.3059 | 0.2927 |

**Headline floor any real model must beat: accuracy 0.5066, macro-F1
0.2242.**

---

## 9. Results

### 9.1 Full benchmark grid (16 cells = 4 models × 4 modalities), CV macro-F1

| Modality | Model | Record-wise CV Macro-F1 | Subject-wise CV Macro-F1 |
|---|---|---|---|
| A: Physiological | Logistic Regression | 0.3202 | 0.3009 |
| A: Physiological | SVM (RBF) | 0.3197 | 0.3249 |
| A: Physiological | Random Forest | **0.3644** | 0.3182 |
| A: Physiological | KNN (k=15) | 0.3160 | 0.3121 |
| B: Behavioral | Logistic Regression | 0.3066 | 0.2810 |
| B: Behavioral | SVM (RBF) | 0.3466 | 0.3192 |
| B: Behavioral | Random Forest | **0.3588** | 0.3356 |
| B: Behavioral | KNN (k=15) | 0.3107 | 0.2726 |
| C: Environmental | Logistic Regression | 0.3772 | 0.3531 |
| C: Environmental | SVM (RBF) | 0.4131 | 0.3718 |
| C: Environmental | Random Forest | **0.4199** | 0.3549 |
| C: Environmental | KNN (k=15) | 0.3586 | 0.3441 |
| D: Fused (All) | Logistic Regression | 0.4015 | 0.3557 |
| D: Fused (All) | SVM (RBF) | **0.4434** | 0.3543 |
| D: Fused (All) | Random Forest | 0.4153 | 0.3112 |
| D: Fused (All) | KNN (k=15) | 0.3517 | 0.3176 |

### 9.2 Best cell per modality

| Modality | Record-wise best | Subject-wise best |
|---|---|---|
| A: Physiological | Random Forest — 0.3644 | SVM (RBF) — 0.3249 |
| B: Behavioral | Random Forest — 0.3588 | Random Forest — 0.3356 |
| C: Environmental | Random Forest — 0.4199 | SVM (RBF) — 0.3718 |
| D: Fused (All) | **SVM (RBF) — 0.4434** | Logistic Regression — 0.3557 |

### 9.3 The hypothesis test itself — this is the key result

| Protocol | Best single modality | Fused | Δ | Verdict |
|---|---|---|---|---|
| Record-wise | C: Environmental (0.4199) | 0.4434 | **+0.0235 (+5.6%)** | **H1 SUPPORTED** |
| Subject-wise | C: Environmental (0.3718) | 0.3557 | **−0.0161 (−4.3%)** | **H1 NOT SUPPORTED** |

> **The fusion advantage only exists under record-wise evaluation. It
> disappears — even reverses — once no test student has been seen during
> training.** This disagreement between the two protocols is the paper's
> central finding, not a footnote.

### 9.4 Overall best model: `D: Fused × SVM (RBF)`

- Record-wise CV macro-F1: **0.4434** (±0.026)
- Subject-wise CV macro-F1: **0.3543** (±0.024)
- Per-class performance on the held-out record-wise test set (n=304):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Low | 0.2917 | 0.4590 | 0.3567 | 61 |
| Moderate | 0.5192 | 0.3506 | 0.4186 | 154 |
| High | 0.3462 | 0.4045 | 0.3731 | 89 |
| **Accuracy** | | | **0.3882** | 304 |
| **Macro avg** | 0.3857 | 0.4047 | **0.3828** | 304 |

Note accuracy (0.3882) is actually *below* the majority-class floor
(0.5066) — yet macro-F1 (0.3828) is far *above* the majority-class macro-F1
floor (0.2242). This combination means the model is **not** just predicting
"Moderate" every time; it's genuinely trading some overall accuracy to
correctly recover the minority Low/High classes — which is the whole point
of using macro-F1 as the headline metric instead of accuracy.

---

## 10. Feature Importance (from the fused Random Forest)

Two complementary views were computed:

- **Impurity-based** (`feature_importances_`): fast, but biased toward
  high-cardinality continuous features and splits credit across collinear
  partners.
- **Permutation importance** on held-out data: measures the actual drop in
  macro-F1 when a feature is randomly shuffled — the more trustworthy of the
  two, since it's measured on the model's actual generalization, not on
  training-time splits.

### 10.1 Top individual features (by permutation importance)

| Feature | Permutation importance | Modality |
|---|---|---|
| `bluetooth_unique_devices` | 0.0508 | Environmental |
| `bluetooth_scans` | 0.0479 | Environmental |
| `gps_points` | 0.0473 | Environmental |
| `activity_samples` | 0.0422 | Physiological |
| `phonelock_minutes` | 0.0271 | Behavioral |
| `active_ratio` | 0.0258 | Physiological |
| `gps_lon_std` | 0.0222 | Environmental |
| `phonecharge_longest_min` | 0.0222 | Physiological |

### 10.2 Aggregate modality contribution within the fused model

(`impurity_per_feature` controls for the fact that blocks have different
sizes — 8, 8, 9 features respectively.)

| Modality | Total impurity | Total permutation | n features | Impurity per feature | Impurity share |
|---|---|---|---|---|---|
| Physiological | 0.3121 | 0.1447 | 8 | 0.0390 | 31.2% |
| Behavioral | 0.2472 | 0.0937 | 8 | 0.0309 | 24.7% |
| Environmental | 0.4407 | 0.2068 | 9 | **0.0490** | **44.1%** |

**Environmental features carry the most importance, both in total and
per-feature.** This lines up with Section 9.3: Environmental is also the
strongest *single* modality, especially under subject-wise (generalization)
evaluation.

---

## 11. Discussion / Interpretation

*(This section explains the "why" behind the numbers — write your paper's
Discussion section in your own words based on this reasoning, don't copy it
verbatim.)*

**Why does fusion help under record-wise but hurt under subject-wise?**
Concatenating all three blocks roughly triples the feature dimensionality
without a proportionate increase in real signal (recall from the correlation
analysis, Section 12, that individual feature correlations with stress are
all weak — the strongest is ~0.14). That extra capacity mostly gives the
model room to memorize *individual students' routines* rather than learn
generalizable stress patterns. When a test student's data was also seen
during training (record-wise), that memorization is rewarded. When the test
student is genuinely new (subject-wise), the same capacity is just variance
— it doesn't help, and can actively hurt (more parameters, same limited
data, more overfitting risk). **Fusion here buys personalization, not
generalization** — a distinction a single stratified split can never reveal.

**Why is the Environmental modality the strongest, especially for unseen
students?** GPS mobility, Bluetooth co-location, and WiFi place diversity
answer "where does this student go and who are they near" — and that kind of
behavioral/routine collapse under stress is more consistent *across
different people* than, say, exact phone-usage habits are. This tracks with
the broader StudentLife literature.

**Why is the Physiological (proxy) block the weakest?** It's reconstructed
from screen-dark bouts and overnight-charging episodes — a *proxy* for
sleep/rest, not an actual physiological sensor (no heart rate, no EDA). This
should be read as a **limitation of what StudentLife could measure in
2013**, not as evidence that physiological signals are inherently
uninformative for stress — a study with a real heart-rate or EDA sensor
could plausibly invert this ranking entirely.

**Are the absolute numbers good?** Macro-F1 in the mid-0.3s to low-0.4s
against a ~0.22 majority-class floor is a **real but modest** effect.
Passive smartphone sensing is, honestly, a weak instrument for predicting
self-reported momentary stress — and the correlation analysis (Section 12)
already signaled this *before* any model was ever fitted (the strongest
single-feature correlation with stress severity was only ~0.14). Reporting
these numbers plainly, without tuning until something crosses an arbitrary
threshold, is more scientifically honest than chasing a bigger number.

---

## 12. Correlation Analysis (from `correlation_analysis.ipynb`)

This is the earlier, exploratory analysis that motivated/validated several
choices in the final pipeline.

- **Mood/stress EMA format:** `happyornot`/`sadornot` are Yes(1)/No(2) gate
  questions; `happy`/`sad` are 1–4 intensity scales only meaningful when the
  gate is "Yes". `Stress.level` is the same non-monotonic 1–5 scale discussed
  in Section 5 — this notebook independently derives both a raw average and
  `pct_stressed` (share of responses landing in the "stressed" options
  {1,2,3}).
- **Daily table construction:** `activity` samples are near-continuous, so
  they're used to anchor which days exist in the table; conversation,
  phonelock, GPS, Bluetooth, SMS, and call features are left-joined on top,
  with missing days filled with 0 (same "no event ≠ missing data" reasoning
  as Section 3.1). Result: 2,883 raw behavior rows + 1,298 EMA rows →
  **1,269 merged daily rows**.
- **Correlation with `mood_score` (n=200 — mood EMA is answered far less
  often than stress EMA) and `stress_level`/`pct_stressed` (n=1,216):**
  Correlations are uniformly weak. Strongest with mood: `conversation_minutes`
  (r=0.171), `active_ratio` (r=0.143), `activity_samples` (r=0.142),
  `bluetooth_unique_devices` (r=0.137). Strongest with stress:
  `active_ratio` (r=0.099), `gps_points` (r=−0.105).
- **Partial correlation, controlling for `bluetooth_unique_devices`:**
  Bluetooth device count shares real variance with `conversation_minutes`
  (r=0.27) and `conversation_count` (r=0.25) — both plausibly pick up
  "people nearby" rather than "actively talking." After partialling
  Bluetooth out, most raw behavior→mood correlations shrink only modestly
  (e.g. `conversation_minutes`: r=0.171 → 0.133 partial), meaning the raw
  correlations are **not** simply an artifact of shared social-context
  signal — they carry at least some independent information. A few features
  (e.g. `bluetooth_scans`: 0.105 → 0.018) shrink almost to zero, meaning
  *their* raw correlation basically *was* riding on the social-context
  signal.
- **Takeaway that fed into the final pipeline:** since every individual
  feature's linear correlation with stress/mood is weak, the final pipeline
  deliberately does **not** promise strong absolute performance — it frames
  the contribution around the *comparison* (modality vs. modality, protocol
  vs. protocol) rather than claiming a high-accuracy stress detector.

---

## 13. Limitations

- **No true physiological channel** — Modality A is a reconstructed proxy
  (sleep/rest + activity), not a real physiological sensor.
- **Small subject pool** — 48 students, one campus, one 10-week term,
  2013-era Android devices. Subject-wise CV folds contain only ~10 students
  each, so those estimates carry wide uncertainty.
- **Label noise** — EMA stress responses are sparse and self-reported; a
  daily mean over as few as 1–3 prompts is a coarse summary of a fluctuating
  internal state. Mood EMA in particular has very low response coverage
  (only 200 of 1,269 days).
- **Class boundary choice** — the 1.0 / 2.5 severity cut points for
  Low/Moderate/High are defensible but not the only defensible choice.
- **No hyperparameter search** — models intentionally use principled
  defaults so the *modality* effect isn't confounded with per-model tuning
  effort. A tuned benchmark would likely raise all numbers, plausibly
  unevenly across models.

## 14. What Would Strengthen the Work (Future Work)

- **Nested CV** with subject-wise outer folds, for any future model tuning.
- **Per-student normalization** (z-score features within each student) to
  explicitly separate *trait* (this person's baseline) from *state* (today's
  deviation from their own baseline).
- **Temporal features** — deviation from a student's own rolling 7-day
  baseline, which is where the broader StudentLife literature finds its
  strongest effects.
- **Ordinal-aware losses/models** that exploit the fact that
  Low → Moderate → High is an ordered target, not a purely nominal one
  (the current models all treat it as flat multi-class).

---

## 15. Reproducibility

| | |
|---|---|
| Random seed | `42` throughout — every split, CV shuffle, and estimator |
| Scaling | `StandardScaler` fit inside a `Pipeline`, never sees validation/test data |
| Leakage guards | Asserted in code: `stress_severity` / `stress_responses` excluded from every modality block |
| Feature cache | `student_daily_features.csv` — delete it to force a full rebuild from raw data |
| Fallback | Synthetic data generator with an identical schema if the real dataset is unreachable; `DATA_SOURCE` always records which tier actually ran |

---

## 16. Repository Map

| Path | What it is |
|---|---|
| `student_mental_states_pipeline.ipynb` | The main, final pipeline — everything in Sections 3–11 of this document comes from here |
| `correlation_analysis.ipynb` | The earlier exploratory correlation study — Section 12 |
| `student_daily_features.csv` | Cached engineered feature table (Tier-1 data source) |
| `correlation_matrix.png` | Exported correlation heatmap figure |
| `term_paper/paper.tex`, `term_paper/references.bib` | IEEE-format term paper skeleton (structure only — content is TODO, must be written by the team) |
| `deliverables/presentation.html`, `deliverables/ml_results_report.html` | Rendered, self-contained HTML presentation and results report (open directly in a browser, no server needed) |
| `PROJECT_EXPLANATION.md` | This file |
