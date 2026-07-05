# Conflict-aware Bayesian combination of muon g-2 HVP inputs

Reproduce (Python >= 3.10; `pip install -r requirements.txt` — numpy >= 2.0 required for `np.trapezoid`):

```
cd analysis
python3 meta.py       # layers W/F/lattice, RE, mixture, sensitivity, LOO -> results/results.json
python3 headline.py   # kappa-marginalized mixture, named BFs, camps      -> results/headline.json
python3 revision.py   # bias-structure family, exact offset, sweeps, MUonE -> results/revision.json
python3 figures.py    # fig1-fig6 (PNG+PDF; deterministic via SOURCE_DATE_EPOCH)
```

Run order matters (figures.py reads all three JSONs). All analyses are exact
enumerations / grid integrations — no MCMC, no RNG (the single posterior-predictive
check in the review harness used a fixed seed). JSON outputs are byte-identical on
a fixed environment; floating-point trailing digits may differ across BLAS builds.
Inputs with sources: `data/inputs.json` (single source of truth; verified against
`sources/*.txt` extractions of the primary PDFs). The accompanying paper is available on arXiv (link to be added). Primary-source PDFs used for input verification are not redistributed here; `data/inputs.json` records the exact table/equation provenance for every input value.
