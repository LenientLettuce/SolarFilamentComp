# Filament analysis and experiments

One-off studies and plot/report generators live here, outside the production
`pipeline/` package. Run them from the repository root with
`python -m experiments.filaments.<module>`.

- `evaluate_bridges`, `report_bridges`: local lower-threshold bridge ablation.
- `evaluate_strict_selection`, `report_strict_selection`,
  `strict_component_selection`: cleaner-input selection ablations.
- `tune_tta_postprocessing`: historical threshold/area/closing study.
- `validate_pruning`, `report_pruning_pq`: weight-pruning study.
- `annotator_*`, `compare_*`, `analyze_*`, `plot_*`: annotation diagnostics,
  comparisons and figures.

Generated maps, figures and score tables remain under `Current_Best_Model/`
and are ignored by Git. Historical study outputs describe the configuration
saved for that study, not necessarily today's production defaults. New
production tuning belongs in `pipeline.evaluate`; it saves the input cleanup
and output bridges together for `pipeline.predict` to reproduce.
