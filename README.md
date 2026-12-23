# Rainfall Prediction using LSTM for Climate Data Analysis

An end-to-end deep learning project for climate rainfall forecasting, designed as a GitHub-ready internship portfolio project for labs such as IIT Gandhinagar Water & Climate Lab.

## Project Overview

This system predicts rainfall for the next 7, 15, and 30 days using historical climate data. It includes data ingestion, preprocessing, feature engineering, LSTM training, baseline model comparison, evaluation reports, and an interactive Streamlit dashboard.

## Key Features

- Automatic CSV loading from `data/raw/`
- Missing value handling with forward fill, backward fill, and mean imputation
- Outlier treatment using IQR capping and Z-score filtering
- Date features: day, month, year, and season
- Lag features: `rainfall_t-1`, `rainfall_t-7`, `rainfall_t-15`, `rainfall_t-30`
- Rolling rainfall statistics for 7, 15, and 30 days
- Deep LSTM model with dropout, early stopping, checkpoints, and learning rate scheduling
- Multi-step forecasting for Day 1 through Day 30
- Model comparison: LSTM, Random Forest, and optional XGBoost
- EDA plots, climate insight summaries, and `prediction_report.pdf`
- Streamlit dashboard for portfolio demonstration

## Dataset Description

Place public climate CSV files in `data/raw/`. The loader accepts flexible column names for:

- Date
- Rainfall
- Temperature
- Humidity
- Wind Speed
- Pressure, if available

Recommended sources include Indian Meteorological Department datasets, Kaggle rainfall datasets, and NOAA Climate Data Online. If no CSV is available, the project generates realistic synthetic demo data so the full pipeline can still be tested.

## Architecture

```text
Climate CSVs
   ↓
Data Preprocessing
   ↓
Feature Engineering
   ↓
LSTM Forecast Model + ML Baselines
   ↓
Evaluation Reports and Visualizations
   ↓
Streamlit Web Dashboard
```

LSTM architecture:

```text
Input Sequence -> LSTM(128) -> Dropout(0.2) -> LSTM(64) -> Dropout(0.2) -> Dense(32) -> Dense(1)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Generate EDA outputs:

```bash
python main.py --eda
```

Train the LSTM and baseline models:

```bash
python main.py --train --epochs 35
```

Run the dashboard:

```bash
streamlit run dashboard/app.py
```

## Outputs

Training creates:

- `models/lstm_model.h5`
- `models/scaler.pkl`
- `models/metrics.json`
- `models/baseline_leaderboard.json`
- `outputs/plots/yearly_rainfall_trend.png`
- `outputs/plots/monthly_rainfall_boxplot.png`
- `outputs/plots/correlation_heatmap.png`
- `outputs/reports/climate_insights.json`
- `outputs/reports/prediction_report.pdf`

## Dashboard Pages

- Home: overview, dataset size, rainfall summary, architecture
- Data Analysis: rainfall trends, monthly distribution, histogram, correlation matrix
- Model Training: training instructions, metrics, loss curves
- Prediction: user inputs for temperature, humidity, and wind speed with 7, 15, and 30 day rainfall forecasts
- Model Comparison: leaderboard for LSTM, Random Forest, and XGBoost when available

## Deployment

Local Streamlit:

```bash
streamlit run dashboard/app.py
```

Docker:

```bash
docker build -t rainfall-lstm .
docker run -p 8501:8501 rainfall-lstm
```

## Future Improvements

- Add station-wise geospatial forecasting
- Use IMD gridded rainfall data with latitude and longitude features
- Add attention-based LSTM or Transformer forecasting
- Integrate live NOAA or IMD data feeds
- Add uncertainty intervals for forecast risk communication

