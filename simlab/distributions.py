"""Probability distribution sampling."""
import numpy as np
from typing import Dict, Any


def sample_distribution(dist_config: Dict[str, Any], rng: np.random.Generator) -> float:
    """
    Sample a value from a distribution specification.

    Args:
        dist_config: Dictionary with 'type' and distribution parameters
        rng: NumPy random number generator

    Returns:
        Sampled value

    Raises:
        ValueError: If distribution type is unknown

    Examples:
        >>> rng = np.random.default_rng(42)
        >>> sample_distribution({'type': 'constant', 'value': 10}, rng)
        10
        >>> dist = {'type': 'uniform', 'low': 0, 'high': 10}
        >>> 0 <= sample_distribution(dist, rng) <= 10
        True
    """
    dist_type = dist_config['type']

    if dist_type == 'constant':
        return dist_config['value']

    elif dist_type == 'uniform':
        low = dist_config['low']
        high = dist_config['high']
        return rng.uniform(low, high)

    elif dist_type == 'normal':
        mean = dist_config['mean']
        std = dist_config['std']
        value = rng.normal(mean, std)

        # Optional clipping
        if 'clip_low' in dist_config:
            value = max(value, dist_config['clip_low'])
        if 'clip_high' in dist_config:
            value = min(value, dist_config['clip_high'])

        return value

    else:
        raise ValueError(f"Unknown distribution type: {dist_type}")
