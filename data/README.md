# Ames data inputs

The repository ships with model artifacts and results. The two raw data files below are needed to retrain or reproduce the analysis and are ignored by Git.

| Required file | Source and shape | Used in |
| --- | --- | --- |
| `raw/kaggle/train.csv` | Ames [Kaggle competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) or [OpenML mirror](https://www.openml.org/d/42165), 1,460 sales with sale prices | Phases 1, 2 and 3, plus Phase 5 artifact generation |
| `raw/ames/AmesHousing.csv` | [De Cock (2011)](https://jse.amstat.org/v19n3/decock/AmesHousing.xls), all 2,930 sales with year and month | Phase 4 walk-forward backtest |

The unlabeled Kaggle test file and data dictionary are optional for the analysis pipeline. The labeled competition subset is used for cross-sectional evaluation. The backtest uses the full dataset in sale-date order.

## Download and validate

Run `make setup` from the repository root first. The following commands download the two core inputs:

```bash
mkdir -p data/raw/kaggle data/raw/ames

.venv/bin/python - <<'PY'
from sklearn.datasets import fetch_openml

data = fetch_openml(data_id=42165, as_frame=True, parser="auto")
data.frame.to_csv("data/raw/kaggle/train.csv", index=False)
PY

curl -fsSL https://jse.amstat.org/v19n3/decock/AmesHousing.xls -o /tmp/AmesHousing.xls
.venv/bin/python - <<'PY'
import pandas as pd

pd.read_excel("/tmp/AmesHousing.xls").to_csv("data/raw/ames/AmesHousing.csv", index=False)
PY

make data-check
```

The loader maps De Cock column names to the Kaggle schema. If the Kaggle download is preferred, place its labeled `train.csv` in the same path. Optional `test.csv` and `data_description.txt` can be taken from that download. Place the description in `data/raw/ames/` for the data-check dictionary parser.
