"""history_matching — Python tools for Bayesian History Matching with GP emulators.

Public API
----------
data_tools
    convert_design_to_input   : scale LHS [0,1] design to physical parameter space
    scale_inputs              : scale parameter values to [0,1]
    maximin                   : maximin subset selection

implausibility
    implausibility            : compute implausibility scores for one target
    nroy_mask                 : NROY mask across all targets
    cutoff_sweep              : print pass-rates over a range of cutoffs

wave
    fit_wave_emulators        : fit one GP emulator per output target
    space_removal             : evaluate implausibility and return NROY points
    select_wave_points        : maximin selection of next-wave run points

sensitivity
    main_effects                 : compute GAM main effects for all parameters × targets
    plot_main_effects            : bar charts — one panel per target
    plot_main_effects_by_param   : bar charts — one panel per parameter
"""

from . import data_tools, implausibility, wave, sensitivity
