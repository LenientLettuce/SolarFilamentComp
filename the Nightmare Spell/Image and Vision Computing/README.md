# Spine-guided contrast and tile routing for solar filament instance segmentation

| Artifact | Contents |
| --- | --- |
| [Manuscript](manuscript.pdf) and [editable source](manuscript_source.zip) | Submitted article, LaTeX, references, pipeline overview and tile-grid figure |
| [Evaluation data](evaluation_data.zip) | Frozen inference settings, public dataset identifiers, paired MAGFiLO score records, SWEFil transfer and stage ablation, coverage measurements, and the image-bootstrap script |
| [Submission notes](submission_notes.txt) | Journal submission context and list of companion files |
| [Competition report](../Kaggle_Solar_Filament_Comp_Nightmare_Spell.pdf) and [editable source](../Kaggle_Solar_Filament_Comp_Nightmare_Spell.zip) | Earlier competition write-up |

Extract `evaluation_data.zip` and run `python bootstrap_magfilo.py` in the extracted directory to recalculate the manuscript's MAGFiLO score and intervals from the per-image records. The score bundle uses the same settings as [active_inference.json](../active_inference.json).

To regenerate predictions, use the [Nightmare runtime](../README.md) with the MAGFiLO JPEGs and public Dataverse annotations. The [paper evaluation commands](../sub%20cross%20data%20eval/README.md) cover the 47-observation SWEFil transfer comparison, its stage ablation, and the 180-image four-view vote. The [coverage record](../preprocessing_validation/epoch42_growth_32_16_8_small_filament_coverage.json) retains the detailed development-frame measurements behind the coverage table.
