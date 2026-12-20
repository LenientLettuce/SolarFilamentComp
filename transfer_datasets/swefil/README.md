# SWEFil evaluation cohort

The source is the [SWEFil release](https://huggingface.co/datasets/antonio-reche/SWEFil) at revision `bc818c69a79266ad0fa91a539359485af57967cf`. The release's original images and annotations belong in the local `download/` directory.

The manuscript used 47 unique observations whose acquisition dates were more than 90 days from every MAGFiLO training and test observation. The [observation audit](observations.csv) records the nearest dates and filament counts used to select these frames. The evaluator uses one polygon annotation set per observation and scores QRF, IRF and ARF. The date buffer reduces the risk of observing the same long-lived structures in training and evaluation.

See the [evaluation commands](../../the%20Nightmare%20Spell/sub%20cross%20data%20eval/README.md) and the [manuscript scoring records](../../the%20Nightmare%20Spell/Image%20and%20Vision%20Computing/evaluation_data.zip).
