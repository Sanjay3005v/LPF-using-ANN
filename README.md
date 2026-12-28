# LPF-using-ANN

An Artificial Neural Network (ANN) regression project for predicting Low-Pass Filter (LPF) performance parameters from geometric input dimensions, implemented in a Jupyter Notebook ([`trialmodel1.ipynb`](trialmodel1.ipynb)).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sanjay3005v/LPF-using-ANN/blob/main/trialmodel1.ipynb)

## Overview

`trialmodel1.ipynb` builds, trains, evaluates, and visualizes multi-output Keras `Sequential` neural networks that map four input parameters (`W1`, `L1`, `W2`, `L2`) to three LPF output metrics:

| Target | Description | Units |
| :--- | :--- | :--- |
| `Fc` | Cut-off Frequency | GHz |
| `BW` | Bandwidth | GHz |
| `IL` | Insertion Loss | dB |

## Tech Stack & Dependencies

Observed libraries used in `trialmodel1.ipynb`:

- **Python** (executed on Python 3.11 in Google Colab)
- **Jupyter Notebook / Google Colab** (`google.colab.files` for model export)
- **TensorFlow / Keras** (`tensorflow`, `Sequential`, `Dense`, `RootMeanSquaredError`)
- **scikit-learn** (`StandardScaler`, `mean_squared_error`, `train_test_split`)
- **pandas** & **NumPy**
- **Matplotlib** (`matplotlib.pyplot`)

## Repository Structure

```text
LPF-using-ANN/
├── README.md           # Project documentation
└── trialmodel1.ipynb   # Notebook containing dataset, ANN models, augmentation, plots, and model export
```

## Notebook Workflow (`trialmodel1.ipynb`)

1. **Dataset & Preprocessing**
   - Loads an embedded 50-sample dataset into a `pandas.DataFrame`.
   - Splits samples into **39 training** (`0:39`), **10 testing** (`39:49`), and **1 validation** (`49:`) records.
   - Standardizes both inputs (`W1`, `L1`, `W2`, `L2`) and targets (`Fc`, `BW`, `IL`) with `StandardScaler`.

2. **Baseline ANN Model (`model`)**
   - Architecture: `Dense(5, activation='sigmoid')` → `Dense(6, activation='sigmoid')` → `Dense(3)`.
   - Compiled with `adam` optimizer, `mean_squared_error` loss, and `RootMeanSquaredError` metric.
   - Trained for `200` epochs, plotted for training vs. validation RMSE, evaluated on the test set, and tested on the held-out validation sample via `scaler_y.inverse_transform`.

3. **Synthetic Data Augmentation & Larger Model (`model_aggressive`)**
   - Generates `2000` synthetic samples by adding Gaussian noise (`noise_factor = 0.05` scaled by feature/target standard deviations) to randomly sampled records, creating a `2050`-sample dataset (`df_augmented`) split 80/20 with `train_test_split(..., random_state=42)`.
   - Re-trains `model` for `200` epochs on the augmented data.
   - Defines and trains `model_aggressive` (`Dense(32, activation='sigmoid')` → `Dense(32, activation='sigmoid')` → `Dense(3)`) for `1000` epochs on the augmented data.

4. **Comparison Plots & Model Export**
   - Plots a 3×2 grid comparing real vs. predicted `Fc`, `BW`, and `IL` values across the training set and combined test/validation sets.
   - Saves the trained `model` to `my_ann_model.keras` and triggers a download in Google Colab via `files.download('my_ann_model.keras')`.

## Usage

### Run in Google Colab

Click the **Open In Colab** badge above, or open directly:
https://colab.research.google.com/github/Sanjay3005v/LPF-using-ANN/blob/main/trialmodel1.ipynb

Run the notebook cells sequentially from top to bottom. Note that the final cell uses `from google.colab import files` to download `my_ann_model.keras`.

### Run Locally

1. Ensure Python 3 is installed along with the required packages (`pandas`, `numpy`, `tensorflow`, `scikit-learn`, `matplotlib`, and a Jupyter environment).
2. Open and run `trialmodel1.ipynb` sequentially.
   *(If running outside Google Colab, skip or comment out the last cell calling `google.colab.files.download('my_ann_model.keras')`.)*
