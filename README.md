# Predictive Maintenance System

A machine-learning project that estimates whether a machine is likely to fail
from its operating conditions. It includes a Random Forest training pipeline,
an exploratory data analysis notebook, and an interactive Streamlit app.

> **Note:** This model provides an estimate, not a guarantee or a substitute for
> maintenance procedures and other machine diagnostics.

## Features

- Train a Random Forest classifier using the supplied AI4I 2020 dataset.
- Inspect the dataset and its failure distribution in a Jupyter notebook.
- Enter machine operating conditions in a web app to see a predicted outcome
  and estimated failure probability.
- Review accuracy, precision, recall, F1 score, ROC-AUC, and a confusion matrix
  after training.

The app accepts the machine type (`L`, `M`, or `H`), air temperature (K),
process temperature (K), rotational speed (rpm), torque (Nm), and tool wear
(min).

## Project structure

```text
app/
  app.py                         Streamlit prediction interface
data/
  ai4i2020.csv                   Training dataset
models/                          Reserved for model artifacts
notebooks/
  eda.ipynb                      Exploratory data analysis
src/
  Model_Building.py              Data preparation, training, and evaluation
  data_inspection.py             Dataset inspection utilities
  models/
    random_forest_model.pkl      Trained classifier used by the app
    scaler.pkl                   Fitted feature scaler
requirment.txt                   Python dependencies
```

## Requirements

Use Python 3.11 or 3.12. The project dependencies are listed in
`requirment.txt`.

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirment.txt
```

### macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirment.txt
```

## Train the model

From the project root, run:

```bash
python src/Model_Building.py
```

The training script reads `data/ai4i2020.csv`, uses a stratified 80/20
train/test split, scales the input features, and trains a class-balanced Random
Forest. It prints evaluation metrics and saves the fitted model and scaler to
`src/models/`.

## Run the web app

From the project root, run:

```bash
streamlit run app/app.py
```

Open the local URL printed by Streamlit, enter the machine measurements, and
select **Predict failure risk**. The app loads the saved model and scaler from
`src/models/` and displays the failure probability and predicted class.

## Dataset and features

The dataset file is `data/ai4i2020.csv`. The training pipeline uses the
temperature, rotational speed, torque, and tool-wear measurements, along with
one-hot encoded machine type. The target is the dataset's `Machine failure`
column. The inspection notebook explores the dataset columns, missing values,
and failure distribution.
