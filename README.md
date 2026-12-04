# Predictive Maintenance System

## Setup

Use Python 3.11 or 3.12. Python 3.15 is too new for the current native data-science packages.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirment.txt
python src\Model_Building.py
streamlit run app\app.py
```

The model training script reads `data\ai4i2020.csv` and saves:

- `src\models\random_forest_model.pkl`
- `src\models\scaler.pkl`
