# Stochastic Processes and Financial Time Series

[![Tests](https://github.com/Balalanca/Stochastic-Processes/actions/workflows/tests.yml/badge.svg)](https://github.com/Balalanca/Stochastic-Processes/actions)

A computational investigation of stochastic dynamics, random walks, self-avoiding paths and statistical scaling in financial time series.

## Overview

This project explores the relationship between microscopic stochastic dynamics and macroscopic statistical properties through numerical simulations and statistical analysis.

The investigation focuses on recurrence, diffusion, geometric constraints and scaling behaviour.

## Simple Random Walks

A discrete random walk in dimension $d$ is defined by

$$
X_n=\sum_{k=1}^{n}\xi_k.
$$

Each increment is independently selected from the positive and negative coordinate directions.

For a simple symmetric random walk,

$$
\mathbb{E}[\|X_n-X_0\|^2]=n.
$$

Numerical experiments investigate recurrence in dimensions one through four.

Simple symmetric random walks are recurrent in dimensions one and two and transient in dimensions three and higher.

### Recurrence Analysis

![Random walk recurrence](results/recurrence.png)

## Self-Avoiding Walks

Self-avoiding walks impose the additional constraint

$$
X_i\neq X_j,\qquad i\neq j.
$$

The resulting correlations produce scaling behaviour different from that of ordinary random walks.

The expected squared displacement follows the asymptotic scaling relation

$$
\mathbb{E}[\|X_n-X_0\|^2]\sim n^{2\nu}.
$$

For two-dimensional self-avoiding walks, the predicted scaling exponent is $2\nu=3/2$.

The simulation uses pivot sampling with explicit burn-in, thinning and self-intersection validation. Thinning does not guarantee independent samples.

### Scaling Analysis

![Self-avoiding walk scaling](results/saw.png)

## Financial Time Series

The financial analysis module investigates the statistical properties of logarithmic price increments:

$$
r_\tau(t)=\log P(t+\tau)-\log P(t).
$$

Mean squared increments are evaluated across multiple time horizons:

$$
M(\tau)=\mathbb{E}[r_\tau(t)^2].
$$

The implementation supports:

- Timestamp validation and chronological sorting
- Positive-price validation
- Duplicate observation detection
- Discontinuity-aware time-series segmentation
- Multi-scale statistical analysis
- Mean squared log-price increment estimation

Only uninterrupted one-minute observation segments are used when calculating lagged increments.

The analysis is descriptive rather than predictive.

## Numerical Methodology

- Monte Carlo simulation
- Seeded random number generation
- Markov chain sampling
- Log-log scaling analysis
- Statistical estimation
- Time-series preprocessing

## Reproducibility

    pip install -r requirements.txt
    python -m pytest -q
    python experiment.py

To analyse financial data:

    python experiment.py --csv path/to/prices.csv

The input CSV must contain `Date`, `Time` and `Close` columns, with dates in MM/DD/YYYY format and times in HHMM format.

The default experiments do not require an external dataset.

Generated figures and numerical outputs are saved in `results/`.

## Technologies

Python, NumPy, Pandas, Matplotlib, probability theory, Monte Carlo methods and statistical modelling.