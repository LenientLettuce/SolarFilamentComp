"""Compatibility import; the cache now ships inside the standalone pipeline package."""
from pipeline.cache import *  # noqa: F401,F403
from pipeline import cache as _cache


def __getattr__(name):
    return getattr(_cache, name)
