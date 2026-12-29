# Experiment Record

**Protocol.** Models were compared with **5-fold stratified CV on train.csv** (5,400 rows, seed 42). Scores on **development.csv** (1,800 rows) were logged next to them as a held-out check, and that file was never used for fitting during the comparison. The machine-readable log of every run is `results/experiment_log.csv`, and the timestamps there are the actual run times.
On the development set, 0.001 Macro-F1 is about 2 records, and the CV std is about 0.006. We therefore treat differences below about 0.005 as noise.

The dates below are when the final reproducible runs were executed.

| # | Date | Question | Setup | Result (CV / dev Macro-F1) | Decision and lesson |
|---|---|---|---|---|---|
| E1 | 2026-12-15 | What is in the data? | Audit of missing values, ranges and class balance | 742/5,400 train rows have ≥1 missing value (cut 198, clarity 171, carat 142, table 140, depth 138). Three impossible rows (x=y=z=0, y=31.8 mm). Classes 37/36/27%. corr(carat, x·y·z) = **0.9988**, carat ≈ 0.00612·x·y·z | Missing carat can be rebuilt from dimensions, so we built **physics-aware imputation**. The classes are only mildly imbalanced, so no resampling is needed. |
| E2 | 2026-12-15 | Which model family? (simple median/mode prep) | 9 models | Majority 0.180; LR 0.940 / 0.929; k-NN 0.937 / 0.918; Tree 0.931 / 0.939; RF 0.951 / 0.940; ET 0.957 / 0.942; GB 0.955 / 0.946; SVM 0.953 / 0.946; HGB 0.953 / 0.947 | Even logistic regression reaches about 0.94, so the problem is mostly size + grade. Tree ensembles and SVM come out on top. |
| E3 | 2026-12-15 | Does physics-aware cleaning help? | Same models with `DiamondCleaner` | HGB 0.953 → **0.958**; Tree 0.931 → 0.947; LR 0.940 → 0.945; ET unchanged | It helps most models on CV. The dev changes are within noise. **Kept.** |
| E4 | 2026-12-15 | Feature ablation (HGB) | raw → +physics impute → +missing flags | 0.9529 → 0.9568 → 0.9584 (CV) | Each step adds a little. Missing flags let the model treat imputed rows with less confidence. |
| E5 | 2026-12-15 | Does ordinal decomposition (our OTE) help? | Flat vs OTE for 4 base models | HGB 0.9584 vs 0.9582 (dev 0.9469 vs 0.9494); SVM 0.9531 vs 0.9540; RF 0.9542 vs 0.9529; LR identical | **Surprising:** alone it gives almost no gain. Strong models already learn the order from carat. We kept it because it makes the members more diverse (see E8). |
| E6 | 2026-12-15 | Tuning | HGB 5 configs; SVM C ∈ {1, 10, 30} | Small trees are best: leaves=7 0.9584 (dev 0.9469), leaves=5 0.9589 (dev 0.9511), leaves=31 0.9534. SVM C=10 best | Lower capacity generalises better because the class boundaries are noisy. Kept leaves=7 (the gain from leaves=5 is within noise). |
| E7 | 2026-12-15 | **Unsuccessful ideas** | balanced class weights; high-capacity HGB; k-NN k=5 | 0.9563 (worse); 0.9541 (worse); 0.9338 (worse) | Reweighting hurt because the imbalance is mild, so it only shifts errors between Mid and Premium. A bigger model overfits boundary noise. |
| E8 | 2026-12-15 | Ensembles | Soft vote 2:1:1 of HGB, RF, SVM, flat vs OTE | flat 0.9593 / 0.9486; **OTE 0.9598 / 0.9502** | **Final model.** Best CV score. On dev, one single model (HGB with 5 leaves, E6) scored slightly higher, 0.9511. That difference is within noise. |
| E9 | 2026-12-15 | Robust to dirty data? (live challenge) | Dev set with 0/10/20/30% extra corruption (missing, typos, "0,71ct", zero dims) | 30% corruption: simple prep **0.734**, physics prep 0.885, final **0.887** | **Biggest effect in the project.** Both pipelines share the same spelling and number cleaning, so the gap comes from physics-aware imputation and the missing-value flags. |
| E10 | 2026-12-15 | **Surprising:** rows with missing carat (dev, n=48) | Compare preps | simple 0.919, physics 0.898 | On clean data, trees already recover size from x, y, z, so imputing carat adds nothing for these rows (1 record difference). Physics imputation pays off when the dimensions are also damaged (E9). |
| Final | 2026-12-15 | Final fit | Same config refit on train+dev (7,200 rows) | Dev (train-only model) **0.9502**, accuracy 0.9522 | 1,400 test predictions written: Budget 518, Mid 502, Premium 380. |

## Error analysis (final model, development set)
* 86 errors out of 1,800. **100% of them are between adjacent tiers** (no Budget↔Premium confusions), and 67 of the 86 involve the Mid/Premium boundary.
* Mean confidence is 0.96 on correct predictions and 0.75 on errors, so the model "knows" when it is unsure.
* The error rows contain missing values slightly more often than average (18.6% vs 13.1%).
* The typical error is a diamond whose features put it right at the $1,500 or $5,000 line. Without the price, such cases cannot be fully separated, which is irreducible noise.
