"""Shared, serializable inference settings for validation and submission."""
import math


DEFAULT_COMPONENT_SELECTION = dict(enabled=True, min_area=100, neighbor_gap=12)
DEFAULT_BRIDGE = dict(enabled=True, low_threshold=.3, max_gap=12,
                      seed_min_area=100, bridge_radius=2, path_box_margin=20)
DEFAULT_ADAPTIVE = dict(shift=64, min_edge_run=8, max_hops=2, trigger_threshold=.65,
                        trigger_min_area=475, trigger_bridge=dict(DEFAULT_BRIDGE))
LEGACY_COMPONENT_SELECTION = dict(enabled=False, min_area=100, neighbor_gap=12)


def integer(value, name, minimum):
    if isinstance(value, bool) or not math.isfinite(float(value)) or int(value) != float(value) or int(value) < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def component_selection_settings(settings=None):
    config = {**DEFAULT_COMPONENT_SELECTION, **(settings or {})}
    if set(config) != set(DEFAULT_COMPONENT_SELECTION) or not isinstance(config['enabled'], bool):
        raise ValueError('Invalid component_selection settings')
    config['min_area'] = integer(config['min_area'], 'selection min_area', 1)
    config['neighbor_gap'] = integer(config['neighbor_gap'], 'selection neighbor_gap', 0)
    return config


def bridge_settings(settings=None, threshold=.65):
    # None explicitly preserves the historical probability_to_instances API.
    config = {**DEFAULT_BRIDGE, **({'enabled': False} if settings is None else settings)}
    if set(config) != set(DEFAULT_BRIDGE) or not isinstance(config['enabled'], bool):
        raise ValueError('Invalid bridge settings')
    for name, minimum in [('max_gap', 1), ('seed_min_area', 1), ('bridge_radius', 0), ('path_box_margin', 2)]:
        config[name] = integer(config[name], f'bridge {name}', minimum)
    config['low_threshold'] = float(config['low_threshold'])
    if not 0 <= config['low_threshold'] < 1:
        raise ValueError('bridge low_threshold must be in [0, 1)')
    if config['enabled'] and not config['low_threshold'] < threshold <= 1:
        raise ValueError('Require bridge low_threshold < prediction threshold <= 1')
    return config


def adaptive_settings(settings):
    if settings is None:
        return None
    config = {**DEFAULT_ADAPTIVE, **settings}
    if set(config) != set(DEFAULT_ADAPTIVE):
        raise ValueError('Invalid adaptive crop settings')
    for key in ('shift', 'min_edge_run', 'max_hops', 'trigger_min_area'):
        config[key] = integer(config[key], key, 1)
    config['trigger_threshold'] = float(config['trigger_threshold'])
    if not 0 < config['trigger_threshold'] <= 1:
        raise ValueError('Adaptive trigger threshold must be in (0, 1]')
    config['trigger_bridge'] = bridge_settings(config['trigger_bridge'], config['trigger_threshold'])
    return config


def small_mask_settings(settings):
    if settings is None:
        return None
    if set(settings) != {'min_area', 'mean_confidence'}:
        raise ValueError('Invalid small-mask settings')
    confidence = float(settings['mean_confidence'])
    if not 0 < confidence <= 1:
        raise ValueError('Small-mask mean confidence must be in (0, 1]')
    return dict(min_area=integer(settings['min_area'], 'small-mask min_area', 1),
                mean_confidence=confidence)
