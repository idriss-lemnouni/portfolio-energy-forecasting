# Renewable Energy Forecasting Platform

## Project overview

Benchmark day-ahead German photovoltaic generation using hourly operating history.

## Business problem and objectives

Grid planning needs transparent forecasts whose information cutoff and daylight errors are visible. The evaluation defines a simple reference, a fixed protocol and output a reader can inspect and reproduce.

## Dataset

Open Power System Data Time Series, 2020-10-06 release. The study selects the UTC timestamp and German aggregate solar generation across 2015–2019.

## Data source and license

Attribute Open Power System Data and its upstream ENTSO-E Transparency source for German solar generation. The provider distinguishes package and underlying source rights. The complete source CSV stays local.

- [Open Power System Data Time Series release and source metadata](https://data.open-power-system-data.org/time_series/2020-10-06/)

## Architecture and technologies

Verified data snapshot → prepared observations → baseline and evaluation → aggregate outputs → offline interactive dashboard.

Python, scikit-learn, Machine Learning, Energy forecasting, Jupyter, JavaScript. The input URLs and content hashes are in [the source manifest](data/source-manifest.json). The [analysis notebook](notebooks/analysis.ipynb) independently reopens the verified inputs and displays the measured results.

## Exploratory analysis, models and evaluation

Create same-hour previous-day and weekly-history features available at 00:00 UTC on issuance day. Compare persistence, climatology and limited-depth boosting. Learn daylight-specific error radii on 2018 and evaluate on 2019. Daily energy sums use one-hour MW intervals.

## Results

Previous-day persistence was selected and posted 1,137 MW MAE on 8,760 test hours. Boosting scored 1,147 MW and climatology 1,422 MW. Daylight profile coverage was 87.7%.

Detailed values are stored in [metrics.json](reports/metrics.json).

## Visualizations

![April forecast](reports/figures/april-forecast.png)

![Generation ramps](reports/figures/generation-ramps.png)

![Hourly error](reports/figures/hourly-error.png)

![Interval coverage](reports/figures/interval-coverage.png)

![Residual density](reports/figures/residual-density.png)

![Solar profile](reports/figures/solar-profile.png)

## Installation and reproducibility

Use Python 3.13 in a virtual environment and run the following commands from the project root. The first run downloads the pinned data over HTTPS and verifies SHA-256. Subsequent runs reuse verified files from `data/raw/`.

```powershell
python -m venv .venv
. .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python study.py
python -m pytest -q
python project_dashboard.py
python -c "import nbformat; from nbclient import NotebookClient; NotebookClient(nbformat.read('notebooks/analysis.ipynb', as_version=4), kernel_name='python3', timeout=180).execute()"
```

## Application demo

Open [the dashboard](dashboard.html) in a browser. Use the metric and available group controls to inspect evaluation results, expand the table for individual aggregates and download the selection as CSV.

![Dashboard in Microsoft Edge](reports/figures/dashboard.png)

## Limitations

Historical generation is assumed available at the issuance cutoff. The analysis uses a vintage series with no site-level generation or historical weather forecast inputs.

## Future improvements

Evaluate numerical weather forecasts with time-stamped availability and separate capacity expansion from forecast error.
