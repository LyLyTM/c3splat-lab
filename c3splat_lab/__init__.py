"""c3splat-lab: exact rational toy model of causal cross-view entropy
conditioning for feed-forward 3D Gaussian Splatting feature compression.

Inspired only by the abstract of arXiv:2612.41138 (C3Splat). This package
does not reproduce the paper's method or numbers; it formalises the
surrounding mechanisms with exact ``fractions.Fraction`` arithmetic:
overlap-driven conditional entropy, geometry side-information cost,
reference reliability gating, causal ordering, and serial decode depth.
"""

from .core import (
    dyadic_entropy,
    independent_bits,
    causal_bits,
    saving_fraction,
    breakeven_overlap,
    effective_overlap,
    net_token_gain,
    gate_threshold,
    cumulative_coverage,
    coverage_saving,
    order_saving,
    best_order,
    serial_depth,
    census_saving_sign,
)

__all__ = [
    "dyadic_entropy",
    "independent_bits",
    "causal_bits",
    "saving_fraction",
    "breakeven_overlap",
    "effective_overlap",
    "net_token_gain",
    "gate_threshold",
    "cumulative_coverage",
    "coverage_saving",
    "order_saving",
    "best_order",
    "serial_depth",
    "census_saving_sign",
]

__version__ = "0.1.0"
