"""End-to-end filament segmentation pipeline.

Stages (each module also runs as ``python -m pipeline.<module>``):

1. ``data``        dataset paths, annotations and the file-disjoint split
2. ``train``       UNet3Plus training on cached 256x256 tiles (``filament_cache.py``)
3. ``predict``     tile a full image, predict, stitch back to 2048x2048, split into filaments
4. ``submission``  pycocotools RLE counts, CSV writer and validator
5. ``evaluate``    local Panoptic Quality (the leaderboard metric) and threshold tuning

``check`` holds the self-tests: ``python -m pipeline.check``.
"""
