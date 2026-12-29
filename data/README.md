# Data

The course data files are not included in this repository.

To run the code, place these files in this folder:

| File | Rows | Contents |
|---|---|---|
| `train.csv` | 5,400 | features + `value_band` |
| `development.csv` | 1,800 | features + `value_band` |
| `final_test_features.csv` | 1,400 | features only |

Columns: `record_id`, `carat`, `cut`, `color`, `clarity`, `depth`, `table`, `x`, `y`, `z`.
`value_band` is `Budget`, `Mid-range` or `Premium`.
