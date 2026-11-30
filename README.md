# Bode Plots, Gain Margin & Phase Margin — Interactive Marimo Site

An interactive Marimo notebook/website for **Process Dynamics & Control**:
Bode plots, gain margin (GM), phase margin (PM), and crossover frequencies
(ω_gc, ω_pc), in a pink & purple theme.

## Tabs
1. **Learn & Explore** — what Bode plots are and how to read them, annotated
   static diagrams, a live interactive Bode explorer (preset process models —
   First-Order, FOPDT, Second-Order, Integrating, Lead-Lag — or your own
   custom transfer function), live GM / PM / ω_gc / ω_pc with stability
   highlighting, and a practice quiz at the bottom.
2. **Code** — the Python that backs the plots and margin calculations.
3. **Code ↔ Concepts** — a side-by-side map from each formula
   (e.g. $PM = 180° + \angle G(j\omega_{gc})$) to the exact code that computes it.

## Live website (GitHub Pages)
One-time setup: in this repo go to **Settings → Pages → Build and deployment**
and set **Source: GitHub Actions**. After that, every push to `main` rebuilds
and publishes the site automatically (see `.github/workflows/pages.yml`) at:

**https://sadiebarker05-web.github.io/BODE/**

## Run it locally
```bash
pip install -r requirements.txt
marimo run bode_app.py
```
Then open the URL Marimo prints (default http://localhost:2718).

To edit/develop:
```bash
marimo edit bode_app.py
```

## Notation & units
- Frequency ω in **rad/s** (log scale), magnitude in **dB**, phase in **degrees (°)**
- GM in **dB**, PM in **°**, time constant τ and dead time θ in **seconds (s)**,
  gain K and damping ratio ζ dimensionless (–)

## Files
- `bode_app.py` — the Marimo app (all three tabs)
- `make_assets.py` — regenerates the static diagrams in `assets/`
- `assets/annotated_bode.svg`, `assets/dead_time_effect.svg` — static teaching diagrams
- `requirements.txt`
