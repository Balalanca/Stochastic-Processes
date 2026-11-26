# Stochastic processes and financial time series

![Tests](https://github.com/Balalanca/Stochastic-Processes/actions/workflows/tests.yml/badge.svg)
Refactored from undergraduate random-walk experiments. The project compares recurrence in dimensions 1–4, samples self-avoiding walks with the pivot algorithm, and studies empirical log-price increments. A straight walk guarantees a valid initial state; burn-in and thinning are explicit. Thinning does not guarantee independent samples.

The expected squared displacement of a simple symmetric walk is n; for 2D self-avoiding walks the predicted scaling is approximately n^1.5. Recurrence means eventual return probability one in dimensions 1 and 2, not a guarantee of return over a finite horizon.

Financial analysis accepts a CSV with Date, Time and Close columns in the original format. It sorts observations, rejects duplicate timestamps, and restricts lagged increments to uninterrupted one-minute segments. It reports descriptive scaling, not a trading signal. Original coursework reported 856,474 rows and a scaling exponent of 1.226 using row-based lags; this result is historical and is not reproduced here because the dataset was not supplied. Obtain the dataset separately from https://doi.org/10.17632/smvny46yrg.1 and verify redistribution terms. Run `python experiment.py --csv path/to/SPX.txt`. Without data only synthetic simulations run. No claims of forecasting or alpha.

## Run
```bash
python -m venv .venv
# Activate the environment for your OS, then:
pip install -r requirements.txt
python -m pytest -q
python experiment.py
```
Generated figures are in `results/`.

## Local verification
Default experiment executed successfully in the preparation environment. Output is recorded in `experiment.log`; generated artifacts are under `results/`. Runtime measurements are machine-dependent.

### Selected output

![Generated experiment result](results/recurrence.png)

