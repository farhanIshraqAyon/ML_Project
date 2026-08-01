# `paper.tex` — Plain-English Walkthrough

This explains every section of the term paper in plain language, so you can
present or defend it without re-deriving anything. It follows `paper.tex`
section by section. Use it to write presentation slides/talking points in
your own words — don't read it verbatim.

---

## The one-sentence version

Can a phone silently watching how much you move, talk, and travel guess
whether you're stressed? A little — and *how* you test that model matters
more than which model you pick: if you let the same student show up in both
training and test data, the model looks decent; if you make it predict on a
student it's never seen before, most of that apparent skill disappears.

---

## Title & Abstract

**What it says:** Predicts daily student stress (Low/Moderate/High) from
passive smartphone sensor data (StudentLife dataset), and tests whether
combining sensor types ("fusion") beats using just one type. Four models,
two evaluation protocols.

**The headline number to remember:** fusion helps under the easy evaluation
(record-wise: 0.443 vs. 0.420 macro-F1, +5.6%) but *hurts* under the honest
evaluation (subject-wise: 0.354 vs. 0.372 macro-F1, −4.3%).

**Why this abstract matters for your presentation:** it's written so the
*disagreement* between the two evaluation protocols is the finding — not
"we built a stress detector." If a listener only hears one sentence, it
should be this one.

---

## 1. Introduction

**What it says:** Surveys are a bad way to measure stress day-to-day (people
forget, answer dishonestly, or just don't fill them out often enough).
Phones passively collect behavior data anyway — can that substitute?

**The subtle point buried here:** most prior work evaluates with a random
train/test split. Because each student contributes ~25 days of data, a
random split puts the *same student* on both sides — so the model can
"cheat" by recognizing a person's habits instead of learning a real
stress signal. This is the setup for the whole paper's contribution.

**Two research questions posed:**
1. Does fusing sensor types help?
2. Does that help survive when tested on a brand-new student?

---

## 2. Related Work

**Status: incomplete, and deliberately left that way.** This section cites
three real papers by name (Sano & Picard; Bogomolov et al.; Saeb et al.) but
their BibTeX entries are **not yet added** to `references.bib` — they were
left unverified on purpose. Your course requires ≥10 verified academic
references and explicitly forbids AI-fabricated citations, so:

- You must personally look up each `[CITATION NEEDED]` placeholder via
  Google Scholar / IEEE Xplore / ACM DL.
- Confirm the claims in the prose (participant counts, accuracy numbers)
  actually match what's in the real paper before you cite it.
- `references.bib` has notes on exactly what's missing.

**Do not present this section as finished** — it's the one piece of the
paper still under construction.

---

## 3. Dataset (Section III)

**Source:** StudentLife — Dartmouth College, 2013, 49 students, Android
phones, 10-week term. Phones logged activity, screen on/off, charging,
conversation, phone lock/unlock, GPS, Bluetooth, WiFi, calls, and SMS.
Students also periodically answered short mood/stress surveys (EMA prompts).

**Unit of analysis:** one row = one *student-day* (a student, on one
calendar date). All of that day's raw sensor events get squashed into
one row of summary numbers.

### Two real bugs you caught (worth mentioning in a presentation — shows rigor):
1. **GPS files had a trailing comma** → pandas silently misread columns,
   shifting every value over by one, so "latitude" was actually reading as
   "longitude." Fixed with `index_col=False`.
2. **Column headers had extra leading spaces** (e.g. `" activity"` instead
   of `"activity"`), silently breaking column lookups. Fixed by stripping
   whitespace on load.

**Zero-fill decision:** if a sensor logged zero events on a day (e.g. no
texts sent), that's recorded as `0`, not "missing" — because "nothing
happened" is real information, not a data gap.

**The tricky target-variable fix (Section III-D):** the survey's 5 stress
options are numbered 1–5, but the numbers *aren't* in stress order — e.g.
option 5 means "feeling great" and option 3 means "stressed out." Using the
raw numbers as-is would have scrambled the entire label. Fixed by remapping
to a 0 (calm) → 4 (stressed) scale, averaging a student's responses per day,
then bucketing into Low / Moderate / High.

**Final sample:** 1,216 student-days, 48 students, 25 features. Moderate is
the majority class at 50.6% — this single number is why the whole paper uses
macro-F1 instead of plain accuracy (explained below).

**Figure 1 (class balance bar chart):** shows the 20% / 50.6% / 29.4%
split across Low / Moderate / High. Point of this chart: a model that just
always guesses "Moderate" gets 50.6% accuracy for doing *nothing* — so raw
accuracy is a misleading scoreboard here.

**Figure 2 (correlation matrix, full-width):** shows how correlated every
pair of engineered features is with each other and with the stress score.
Two things to point out if asked:
- Some features are highly redundant (e.g. `phonelock_minutes` and
  `phonelock_count`, r=0.78) because they're just different summaries of
  the same underlying behavior (how long/how often the phone was locked).
- **No single feature correlates strongly with stress** — the best is only
  r≈0.14. This is the paper's early warning sign that no model will get
  dramatically high accuracy, and it's honestly reported rather than hidden.

---

## 4. Methodology (Section IV)

**Modality blocks (Table I):** features are grouped into 4 buckets:
- **A — Physiological (proxy):** activity level, screen-dark time,
  charging patterns — used as a stand-in for sleep/rest, since the phone
  has no actual heart-rate or stress sensor.
- **B — Behavioral:** conversation time, phone lock/unlock, texts, calls.
- **C — Environmental:** GPS movement, Bluetooth (who's nearby), WiFi.
- **D — Fused:** all of the above combined (25 features).

**Models (4, chosen for different "thinking styles"):**
- Logistic Regression — simple, linear, interpretable baseline.
- SVM (RBF kernel) — can learn curved/complex decision boundaries.
- Random Forest — tree-based, captures feature interactions, also gives
  you feature importance for free.
- KNN (k=15) — "look at the 15 most similar days and vote."

**The two evaluation protocols — this is the core methodological idea:**
- **Record-wise:** split rows randomly. 45 of 48 students end up in *both*
  train and test. Models can partly succeed by learning "this particular
  student tends to behave like X" → simulates *"I already know this
  student, predict their mood today."*
- **Subject-wise:** split by *student*, not by row — 36 students only ever
  appear in training, 12 only ever appear in testing. Zero overlap. →
  simulates *"a brand-new student uses this app for the first time."*

If asked "why two protocols instead of one," the answer is: a single random
split can't tell you whether your model actually generalizes to new people,
or is just memorizing individuals. Running both is what exposes that gap.

**Why macro-F1 instead of accuracy:** macro-F1 scores Low, Moderate, and
High *equally*, so a model can't win just by always guessing the majority
class. Accuracy can look fine while a model is secretly ignoring the
minority classes entirely — macro-F1 can't be gamed that way.

---

## 5. Results (Section V)

**Baseline table:** "Always guess Moderate" scores 0.5066 accuracy / 0.2242
macro-F1. Any real model has to beat the macro-F1 number (0.2242) to prove
it's doing something smarter than guessing.

**Figure 3 (two-panel bar chart, record-wise vs subject-wise):** all 16
combinations of 4 models × 4 modalities, both protocols. Read it as: "which
bars are tallest, and does that ranking change between the top and bottom
panel?" It does — that's the point.

**Table III / Figure 4 — the single most important result in the paper:**

| Protocol | Best single modality | Fused | Difference |
|---|---|---|---|
| Record-wise | Environmental — 0.420 | **0.443** | fusion wins by +5.6% |
| Subject-wise | Environmental — 0.372 | 0.354 | fusion *loses* by −4.3% |

Plain-language explanation for your talk: combining all the sensor types
gives the model more to work with, but most of that "extra information" is
really just more detail about *this particular student's habits* — useful
if you've already met them, useless (or actively distracting) if you
haven't. That's why fusion helps in one setting and hurts in the other.

**Figure 5 (confusion matrices, 4 panels):** shows exactly what each
modality's best model gets right/wrong. Panel D (Fused × SVM) is the
overall best model. Note its accuracy (38.8%) is *below* the "always guess
Moderate" baseline (50.7%) — but its macro-F1 (0.383) is much *higher* than
that baseline's macro-F1 (0.224). That's not a contradiction: the model is
trading away "safe" majority-class guesses to actually catch some of the
Low- and High-stress days, which is the whole reason macro-F1 was chosen as
the headline metric.

**Table IV (per-model results on the Fused modality):** shows that
different models make very different tradeoffs — e.g. Random Forest gets
the highest raw accuracy (52.3%) by leaning on the majority class, while SVM
gets the best macro-F1 (0.383) by spreading its guesses more evenly across
classes.

**Figure 6 (feature importance, two panels):** Environmental features
(`bluetooth_unique_devices`, `bluetooth_scans`, `gps_points`) matter most —
both by "how much they help the tree structure" (left panel) and by "how
much performance drops if you scramble that column" (right panel, the more
trustworthy measure). This lines up with Environmental also being the
strongest *single* modality for unseen students.

---

## 6. Discussion (Section VI)

**Why does fusion help in one setting and hurt in the other?** Combining
three feature blocks roughly triples the number of inputs, but the paper
already showed (Fig. 2) that no individual feature is strongly linked to
stress. More inputs without more real signal mostly gives the model extra
room to memorize individual quirks. That memorization is rewarded when the
test student was already seen in training (record-wise) and is just noise
when the test student is new (subject-wise).

**Why is Environmental sensing the strongest, especially for new
students?** Where you go and who's physically near you turns out to be a
more *universal* stress signal across different people than, say, exact
phone-checking habits, which vary a lot person to person.

**Why is Physiological the weakest?** Because it isn't really
physiological — StudentLife (2013) had no heart-rate or skin-conductance
sensor, so "Physiological" here is really just screen/charging patterns
standing in for sleep and rest. This is a limitation of the *dataset*, not
proof that real physiological signals wouldn't help.

**Is 0.35–0.44 macro-F1 "good"?** Modest but real. The paper is explicit
that phone sensing alone is a comparatively weak instrument for guessing
momentary self-reported stress, and that this was signaled early by the
weak correlations in Fig. 2 — before any model was even trained. The paper
chooses to report that honestly rather than tune numbers up to look better.

### Limitations (good material for a "Q&A" slide)
- No real physiological sensor — proxy only.
- Small (48 students), single university, one term, 2013 data — may not
  generalize to other populations or newer phone usage patterns.
- Weak feature-level signal (max r≈0.14) caps what any model can extract.
- No exhaustive hyperparameter tuning — numbers might shift a little with
  tuning, but the record-wise vs. subject-wise gap should hold regardless.
- The stress label is still self-reported, so it isn't a perfectly
  objective ground truth either.

---

## 7. Conclusion

Restates the core finding: fusion helps under record-wise (easy, optimistic)
evaluation, but the advantage disappears — and slightly reverses — under
subject-wise (honest, deployment-realistic) evaluation. The practical
takeaway: **if you evaluate a personal-sensing model with a naive random
split, you'll likely overestimate how well it works on new users.**
Environmental sensing (movement + who's nearby) is the most consistently
useful signal across both settings.

---

## AI Usage Statement — still a TODO, and it's on you

This section is intentionally left blank (`TODO`) in the paper. You need to
write it yourself, honestly and specifically — e.g. what AI helped with
(pipeline scaffolding, LaTeX structuring, prose drafting) versus what you
verified/wrote/decided yourselves (research question, modeling choices,
citation verification, final numbers). Don't leave it generic — many
courses treat a vague or dishonest AI statement as worse than admitting
heavy AI use.

---

## Quick-reference numbers (for slides / Q&A)

| Quantity | Value |
|---|---|
| Student-days / students | 1,216 / 48 |
| Features (fused) | 25 |
| Majority class share (Moderate) | 50.6% |
| Majority-class baseline accuracy / macro-F1 | 0.5066 / 0.2242 |
| Best single modality (record-wise) | Environmental, 0.420 |
| Best single modality (subject-wise) | Environmental, 0.372 |
| Fused macro-F1 (record-wise) | 0.443 (**+5.6%** vs. best single) |
| Fused macro-F1 (subject-wise) | 0.354 (**−4.3%** vs. best single) |
| Overall best model | SVM (RBF), Fused features |
| Strongest single feature correlation with stress | r ≈ 0.14 (`indoor_ratio`) |
| Top features by permutation importance | `bluetooth_unique_devices`, `bluetooth_scans`, `gps_points` |

---

## What's still unfinished in the paper itself

1. **Related Work** — 3 citations named but unverified/not in `.bib` yet;
   need ≥5 more references (course requires ≥10 total).
2. **AI Usage Statement** — must be written truthfully by you.
3. Recommended: test-compile `paper.tex` (e.g. on Overleaf) before
   submission — it hasn't been compiled locally since no LaTeX toolchain is
   installed on this machine.
