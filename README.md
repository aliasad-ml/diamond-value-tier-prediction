# Diamond Value-Tier Prediction

Predicts whether a diamond is **Budget** (under $1,500), **Mid-range** ($1,500 to $4,999) or **Premium** ($5,000 and above) from its weight, grades and dimensions, without seeing the price.

Final group project for a Machine Learning course at Nanchang University, December 2026.

## Results

| Measure | Score |
|---|---|
| Macro-F1, 1,800 held-out development rows | **0.950** |
| Accuracy, same rows | **95.2%** |
| Macro-F1, 5-fold cross-validation | 0.960 ± 0.006 |

All 86 development errors are between neighbouring tiers. No Budget stone was predicted as Premium, or the other way round.

![Confusion matrix](figures/fig4_confusion.png)

## How it works

1. **Clean.** Fix grade spellings, read numbers stored as text (`0,71ct`) and turn impossible sizes into missing values.
2. **Rebuild missing sizes.** Carat is almost proportional to `x * y * z` (r = 0.9988), so a missing weight or dimension can be estimated from the others.
3. **Build 16 features**, including log carat, volume, a colour + clarity score and missing-value flags.
4. **Use the order of the tiers.** Each model answers two yes/no questions: is the price at least $1,500, and is it at least $5,000? (Frank and Hall, 2001)
5. **Vote.** Average the probabilities of gradient boosting, random forest and an RBF SVM, weighted 2:1:1.

![Carat and volume](figures/fig2_carat_volume.png)

## What we learned

- **Handling bad data mattered more than the model choice.** With 30% extra simulated corruption, the final model kept 0.887 Macro-F1, while a pipeline with simple median/mode filling fell to 0.734.
- **The ordered approach alone added almost nothing** (0.9582 against 0.9584 in cross-validation). Its small gain appeared only inside the ensemble.
- **Small trees beat large ones.** Class weights and a higher-capacity model both lowered the score.

![Robustness](figures/fig5_stress.png)

Every run is listed in [EXPERIMENTS.md](EXPERIMENTS.md).

## Limitations

- The top models differ by less than the cross-validation noise. One single model scored slightly higher on the development set (0.951), so the ensemble is not clearly better than it.
- The corruption test uses problems we simulated. Real files may contain others.
- Many remaining errors are stones close to a price boundary, which are hard to separate without the price.

## Run it

The course data is not included. See [data/README.md](data/README.md) for the files needed.

```bash
pip install -r requirements.txt
python src/run_experiments.py    # all experiments and figures, about 6 minutes
python src/train.py              # final model and predictions
python src/predict.py --input new_file.csv --output predictions.csv
```

`predict.py` works after `train.py` has created the model.

## Code

| File | Purpose |
|---|---|
| `src/features.py` | cleaning, imputation and features |
| `src/models.py` | compared models, ordinal wrapper and final ensemble |
| `src/run_experiments.py` | experiments, tables and figures |
| `src/stress.py` | simulates dirty data |
| `src/train.py`, `src/predict.py` | final training and prediction |

## Team

- **Ali Asad:** model comparison, tuning, final training and error analysis
- **Ahmad Asad:** data cleaning, ordinal method, ensemble and robustness study
