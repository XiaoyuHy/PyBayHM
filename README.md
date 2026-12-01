# PyBayHM

PyBayHM is a Python toolkit for Bayesian History Matching (HM) with Gaussian Process emulators.

PyBayHM provides a lightweight, dependency-minimal toolkit for calibrating complex computer models against observational data using the NROY (Not Ruled Out Yet) iterative wave approach.

## Overview

The toolkit contains two main modules:

`GPemulator/`: a Gaussian Process emulator with ARD squared-exponential kernel, polynomial mean function, and Cholesky-based inference.  
`history_matching/`: tools for implausibility calculation, space removal, Latin Hypercube design, sensitivity analysis and multi-wave design selection.

Worked example scripts for JULES land-surface model runs are included, but the toolkit is general and can be applied to any computer model.

---

## File descriptions

The repository contains the following folders:

`GPemulator/`: GP emulator module — kernel, fitting, and Cholesky linear algebra utilities.  
`history_matching/`: History matching module — data tools, implausibility, wave management, and sensitivity analysis.

A brief description of the files in each folder is given below.

### `GPemulator/`

`GPemulator/__init__.py`: exports `GPEmulator` and `fit_GP`.  
`GPemulator/emulator.py`: the `GPEmulator` class with ARD squared-exponential kernel, polynomial mean function, `fit()`, `predict()`, and `neg_logpost_and_grad()` for hyperparameter optimisation.  
`GPemulator/fitting.py`: `fit_GP()` — multi-restart L-BFGS-B optimisation of GP hyperparameters.  
`GPemulator/linalg/cholesky.py`: Cholesky factorisation and solve utilities (`ChoInv`, `fixed_cholesky`, `cholesky_factor`).  
`GPemulator/linalg/linalg_utils.py`: matrix utilities for GP inference — `calc_Ainv`, `calc_mean_params`, `calc_A_deriv`, `calc_R`, `logdet_deriv`.

### `history_matching/`

`history_matching/data_tools.py`: data utilities — `convert_design_to_input`, `scale_inputs`, `unscale_inputs`, `generate_lhs_design`, `maximin`.  
`history_matching/implausibility.py`: core HM calculations — `implausibility_scores`, `all_implausibilities`, `nroy_mask`, `cutoff_sweep`, `per_target_pass_rates`, `inflate_target_sigma`.  
`history_matching/wave.py`: wave management — `fit_wave_emulators`, `space_removal`, `iterative_space_removal`, `select_wave_points`.  
`history_matching/sensitivity.py`: GAM-based main-effects sensitivity analysis — `main_effects`, `sensitivity_rankings`, `plot_main_effects`. Requires `pygam`.

### Top-level scripts

`jules_emulation_example.py`: fit and validate a single GP emulator on a random sample from the wave CSV, with leave-one-out (LOO) diagnostic plots. Used as a lightweight worked example and imported by `jules_hm_example.py` for its plotting utilities.  
`jules_hm_example.py`: full multi-output HM workflow — sensitivity analysis, emulator fitting (or loading from file), LOO validation, space removal, iterative NROY accumulation, maximin design selection, and wave-points visualisation.  
`diagnostics.py`: post-wave diagnostic plots — GPP/LE density comparisons, scatter plots, and per-target NROY analysis.  
`test_single_output.py`: minimal single-output test — fit one GP to any target column in a wave CSV, run LOO validation, and save diagnostic plots.

---

## Workflow

The basic HM workflow is as follows. Please read all corresponding sections below for details.

1. Prepare your wave data CSV with parameter columns and output target columns.
2. Run sensitivity analysis to identify the most influential parameters.
3. Fit GP emulators (one per output target) on Wave 1 design points.
4. Validate emulators using LOO diagnostic plots.
5. Load observational targets with measurement uncertainties.
6. Run space removal — evaluate implausibility and extract NROY points.
7. Iteratively sample LHS candidates and filter to accumulate sufficient NROY points.
8. Select next-wave run points using a maximin design.
9. Run the simulator on the new design and repeat from step 3.

---

## Quick start

### Single-output emulator test

To fit one GP to a single output from your wave CSV:

```
python test_single_output.py --data_csv wave1/my_wave1.csv
```

This fits a GP to `gpp_smoothed_max` by default (edit `TARGET` at the top of the script), runs LOO validation, and saves diagnostic plots to `test_output/`.

Optional arguments:

```
--target     output column to emulate (default: gpp_smoothed_max)
--n_train    number of training rows (default: 200)
--n_restarts number of hyperparameter optimisation restarts (default: 15)
--degree     GP mean degree: 0 = constant, 1 = linear (default: 1)
--output     output folder for plots (default: test_output)
```

### Single-output emulation example

To fit and validate a single-output GP emulator on 50 random samples from the wave CSV:

```
python jules_emulation_example.py \
    --wave_csv wave1/IT_Col_comprehensive_metrics_with_seasonal_demeaned_nee_wave1.csv \
    --target gpp_smoothed_max \
    --n_sample 50 \
    --output wave1
```

Optional arguments:

```
--wave_csv   wave ensemble CSV (default: wave1/IT_Col_...wave1.csv)
--target     output column to emulate (default: gpp_smoothed_max)
--n_sample   number of random rows to sample (default: 50)
--seed       random seed for reproducible sampling (default: 80)
--rbf        True = isotropic RBF kernel; False = ARD (default: True)
--degree     GP mean degree: 0 = constant, 1 = linear (default: 0)
--n_restarts number of hyperparameter optimisation restarts (default: 3)
--output     output folder for plots and emulator pickle (default: ./output)
```

### Full HM workflow

To run the complete multi-output HM pipeline:

```
python jules_hm_example.py --wave_folder wave1 --output wave1
```

To skip emulator fitting and load previously saved emulators:

```
python jules_hm_example.py --wave_folder wave1 --load_emulators --no_sensitivity
```

This runs all nine steps, saves emulators as `.pkl` files, writes the NROY points to `nroy_points.csv`, and saves the next-wave design to `inputsWave2.csv`.

Optional arguments:

```
--wave_folder    folder containing wave CSV data (default: wave1)
--data_csv       wave ensemble CSV (defaults to <wave_folder>/IT_Col_...wave1.csv)
--obs_csv        observed targets CSV (defaults to <wave_folder>/IT-Col_obs_...csv)
--output         output folder (defaults to <wave_folder>)
--n_train        number of training points (default: 200)
--n_runs         number of next-wave run points to select (default: 250)
--n_nroy         NROY points to accumulate (default: 1000)
--cutoff         implausibility cutoff (default: 3.0)
--n_restarts     GP hyperparameter optimisation restarts (default: 3)
--degree         GP mean degree: 0 = constant, 1 = linear (default: 1)
--no_sensitivity skip sensitivity analysis
--load_emulators load emulators from <output>/emulators.pkl instead of fitting
```

### Diagnostics

To produce post-wave diagnostic plots after Wave 1:

```
python diagnostics.py \
    --wave1_csv  wave1/IT_Col_comprehensive_metrics_with_seasonal_demeaned_nee_wave1.csv \
    --impl_csv   wave1/implausibility_scores.csv \
    --obs_csv    wave1/IT-Col_obs_seasonal_metrics_uncertainty_monthly_percentiles_demeaned_nee.csv \
    --output     wave1
```

This saves `diag_gpp_density.png`, `diag_gpp_le_scatter.png`, and `diag_individual_nroy.png` to the output folder.

---

## Configuration

At the top of `jules_hm_example.py`, `jules_emulation_example.py`, and `test_single_output.py`, edit the following to match your experiment:

`PARAM_NAMES`: list of parameter column names in your wave CSV.  
`PAR_RANGES`: dict of `{param_name: (lower, upper)}` physical ranges.  
`TARGET_NAMES`: list of output column names to emulate (HM script only).  
`LE_INFLATE_FACTOR`: sigma inflation factor for targets with known observation uncertainty underestimates (default: 15 for FLUXNET latent heat; set to 1.0 to disable).

---

## GP emulator details

The emulator uses a squared-exponential (RBF) kernel with Automatic Relevance Determination (ARD):

```
k(x, x') = sigma^2 * exp(-0.5 * sum_d (x_d - x'_d)^2 / w_d^2)
```

together with a polynomial mean function (degree 0 = constant, 1 = linear) and a nugget term for numerical stability.

Hyperparameters `theta = [log_sigma, log_w_1, ..., log_w_d, log_nugget]` are optimised by maximising the log marginal likelihood using L-BFGS-B with multiple random restarts.

Leave-one-out (LOO) predictions are computed analytically via the Cholesky shortcut — no refitting required:

```
var_loo_i = 1 / (K^{-1})_{ii}
mu_loo_i  = y_i - (K^{-1} y)_i / (K^{-1})_{ii}
```

---

## History matching details

A candidate point `x` is Not Ruled Out Yet (NROY) at wave `w` if its implausibility

```
I(x) = |E[f(x)] - z| / sqrt(Var[f(x)] + sigma_obs^2)
```

is at or below the cutoff (default: 3) for **all** output targets simultaneously.

Multi-output emulation trains one independent GP per target. NROY status requires passing all targets simultaneously.

Space removal proceeds iteratively: large batches of LHS candidates are generated and filtered until the required number of NROY points is accumulated. Next-wave run points are selected from the NROY set using a greedy maximin algorithm to maximise space-filling.

**NROY visualisation:** the HM script produces a pairs plot with scatter on the lower triangle, KDE density on the diagonal, and blank upper triangle. Earlier waves are coloured yellow to orange; the latest wave is always purple on top. The plot is saved as `nroy_wave_points.png` and `nroy_wave_points.pdf`.

**Cutoff selection and model discrepancy**

The implausibility cutoff (default: 3.0) controls how strictly candidates are ruled out. The toolkit provides a `cutoff_sweep()` function that prints pass-rates across a range of cutoffs, which is a practical starting point for calibration: run the sweep, inspect how much of the input space survives at different thresholds, and adjust accordingly. For a first wave, a cutoff of 3.0 is a standard choice grounded in Pukelsheim's three-sigma rule, but if NROY space collapses too aggressively — for example because the simulator cannot closely reproduce observations even with well-chosen parameters — raising the cutoff to 3.5 or 4.0 is a reasonable pragmatic response.

A more principled treatment of this issue is model discrepancy: an explicit term `sigma_d` added to the implausibility denominator to account for the fact that no parameter setting will make an imperfect model match observations exactly. Model discrepancy is not currently modelled in this toolkit. The observation uncertainty inflation (e.g. `LE_INFLATE_FACTOR`) applied here serves a related purpose — correcting for known underestimation of `sigma_obs` in FLUXNET energy balance data — but is not a substitute for a fully specified discrepancy term. Incorporating model discrepancy as a structured component of the implausibility calculation is planned for a future version.

---

## Sensitivity analysis

Sensitivity analysis uses GAM-based main effects: for each parameter `i` and target `j`, a univariate GAM is fitted and the main effect is estimated as

```
Var(GAM fitted values) / Var(y_j)
```

Requires `pygam` (`pip install pygam`).

---

## Dependencies

Core:

```
numpy
scipy
pandas
matplotlib
```

Optional:

```
pygam      # for sensitivity analysis
pyDOE2     # for Latin Hypercube sampling (falls back to random if absent)
```

Install with:

```
pip install numpy scipy pandas matplotlib pygam pyDOE2
```

---

## Inputs

Your wave CSV should have:

- one column per parameter (names matching `PARAM_NAMES`)
- one column per output target (names matching `TARGET_NAMES`)
- physical (un-scaled) parameter values — the toolkit scales internally to [0, 1]

The parameter ranges `PAR_RANGES` must cover the full prior input space used to generate the design, not just the range of values in the training data.

---

## Outputs

`jules_hm_example.py` saves the following to the specified output folder:

`inputs.csv`: all ensemble input parameter values used in the wave.  
`sensitivity_main_effects.png/.pdf`: bar charts of GAM main effects per target.  
`sensitivity_rankings.csv`: parameter sensitivity rankings per target.  
`loo_insample_<target>.png/.pdf`: LOO in-sample prediction scatter plots.  
`loo_params_<target>.png/.pdf`: LOO residual plots per input parameter.  
`emulators.pkl`: fitted GP emulator objects (one per target); reload with `--load_emulators` to skip refitting.  
`implausibility_scores.csv`: implausibility scores for 20,000 LHS candidates across all targets.  
`nroy_points.csv`: NROY parameter points after space removal.  
`nroy_wave_points.png/.pdf`: parameter pairs plot coloured by wave (prior space in yellow, NROY in purple).  
`implausibility_distributions.png/.pdf`: histograms of implausibility scores per target.  
`inputsWave2.csv`: next-wave design points selected by maximin from the NROY set.  
`baseline_samples.csv`: remaining NROY baseline retained for subsequent waves.

---

## Notes

All computations are in Python.
