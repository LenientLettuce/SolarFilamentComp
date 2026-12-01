# Frozen balanced ridge router and segmentation experts

The active ranker loads the router checkpoint, its three source snapshots in `routing_code/`, and the best checkpoints of the base, small and large experts from this directory. The loader verifies the router checkpoint and source files against `routing.json`. The router applies multiscale dark ridge detection to native frames and scores candidate 256 px crops at the fixed cutoff of 0.08343505859375.

The experts use three-view test-time augmentation and Hann blending. The active ranker applies the settings from its training manifest when it turns their probability maps into mask candidates.
