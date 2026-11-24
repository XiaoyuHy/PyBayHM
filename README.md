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

`history_matching/data_tools.py`: Python equivalents of `dataTools.R` — `convert_design_to_input`, `scale_inputs`, `unscale_inputs`, `generate_lhs_design`, `maximin`.  
`history_matching/implausibility.py`: core HM calculations — `implausibility_scores`, `all_implausibilities`, `nroy_mask`, `cutoff_sweep`, `per_target_pass_rates`, `inflate_target_sigma`.  
`history_matching/wave.py`: wave management — `fit_wave_emulators`, `space_removal`, `iterative_space_removal`, `select_wave_points`.  
`history_matching/sensitivity.py`: GAM-based main-effects sensitivity analysis — `main_effects`, `sensitivity_rankings`, `plot_main_effects`. Requires `pygam`.

### Top-level scripts

`jules_emulation_example.py`: fit and validate a single GP emulator on JULES wave data, with leave-one-out (LOO) diagnostic plots.  
`jules_hm_example.py`: full multi-output HM workflow replacing `emuMOGP.R` — sensitivity analysis, emulator fitting, LOO validation, space removal, iterative NROY accumulation, and maximin design selection.  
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

### Full emulation example

To fit and validate a single-output GP emulator with LOO plots:

```
python jules_emulation_example.py --data_csv wave1/my_wave1.csv --output wave1
```

### Full HM workflow

To run the complete multi-output HM pipeline:

```
python jules_hm_example.py --wave_folder wave1 --output wave1
```

This runs all nine steps, saves emulators as `.pkl` files, writes the NROY points to `nroy_points.csv`, and saves the next-wave design to `inputsWave2.csv`.

---

## Configuration

At the top of `jules_hm_example.py` and `test_single_output.py`, edit the following to match your experiment:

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

**NROY visualisation:** the HM script produces a pairs plot with scatter on the lower triangle, KDE density on the diagonal, and blank upper triangle. Points are coloured per wave using the viridis-D reversed palette. The plot is saved as `nroy_wave_points.png` and `nroy_wave_points.pdf`.

---

## Sensitivity analysis

Sensitivity analysis uses GAM-based main effects: for each parameter `i` and target `j`, a univariate GAM is fitted and the main effect is estimated as

```
Var(GAM fitted values) / Var(y_j)
```

This is equivalent to the sensitivity loop in the R script. Requires `pygam` (`pip install pygam`).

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

`sensitivity_main_effects.png/.pdf`: bar charts of GAM main effects per target.  
`loo_insample_<target>.png/.pdf`: LOO in-sample prediction scatter plots.  
`loo_params_<target>.png/.pdf`: LOO residual plots per input parameter.  
`emulators.pkl`: fitted GP emulator objects (one per target).  
`nroy_points.csv`: NROY parameter points after space removal.  
`nroy_wave_points.png/.pdf`: parameter pairs plot coloured by wave.  
`nroy_parameter_space.png/.pdf`: parameter density plots — all / NROY / ruled-out.  
`inputsWave2.csv`: next-wave training + validation design points (maximin selected).  
`baseline_points.csv`: remaining NROY baseline for subsequent waves.

---

## Notes

All computations are in Python.
