Data behind Table 3 and Figure 10a of the STABLE reproduction.

table3_auc.csv -- link-prediction AUC, one row per (source, graph, algorithm).
  source:
    paper                                     values printed in the paper's Table 3
    repro_code_hyperparams                    our runs, hyperparameters from the released code
                                              (15 trials; matches the paper; use this for the main comparison)
    repro_paper_hyperparams                   our runs, hyperparameters stated in the paper's Appendix A.5 (5 trials)
    repro_paper_hyperparams_shared_graph_fix  as above, but each method trains on its own copy of the
                                              graph (fixes Stable LE modifying the graph LINE trains on)
  mean, sd, se      across trials (sd/se not available for the paper)
  ci95_halfwidth    ours: 1.96 * se.  paper: the +/- value printed in its Table 3
                    (the paper does not say how its interval was computed)
  n_trials          number of trials

fig10a_stability_ratio.csv -- mean stability error of STABLE divided by the base algorithm's.
  repro_ratio             our value (one run per graph, d=32, seed 0) -- no error bars exist
  paper_ratio_digitized   read off the paper's bar chart (no numbers are given in the paper);
                          accurate to about +/-0.003 for LE and +/-0.0002 for LINE.
                          Blank for Autonomous Systems, which the paper's figure does not include.
  Below 1 means STABLE made the degenerate core more stable.
