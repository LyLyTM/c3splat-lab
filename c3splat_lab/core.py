"""Exact rational model of causal cross-view entropy conditioning.

Model
-----
Each of ``V`` views carries ``N`` latent tokens.  A fresh token costs
``H0`` bits under the single-view prior (dyadic distributions make ``H0``
an exact Fraction).  A fraction ``q`` of a view's tokens are *copyable*
from previously decoded views once geometry aligns them: conditioned on
the reference, those tokens cost 0 bits.  Conditioning is not free: each
view after the first pays ``G`` bits of geometry side information
(predicted depth / camera metadata charged to the stream), and a copied
token is wrong with probability ``e`` (misalignment), in which case a
correction of ``c`` bits must be sent.

All quantities are ``fractions.Fraction``; no floats anywhere.
"""

from fractions import Fraction
from itertools import permutations


def _f(x):
    return x if isinstance(x, Fraction) else Fraction(x)


def dyadic_entropy(probs):
    """Entropy in bits of a dyadic distribution (each p = 1/2^k).

    Exact: H = sum p_i * k_i.  Raises ValueError for non-dyadic p or a
    distribution that does not sum to 1.
    """
    probs = [_f(p) for p in probs]
    if sum(probs) != 1:
        raise ValueError("probabilities must sum to 1")
    h = Fraction(0)
    for p in probs:
        if p <= 0 or p.numerator != 1 or (p.denominator & (p.denominator - 1)):
            raise ValueError(f"not dyadic: {p}")
        k = p.denominator.bit_length() - 1
        h += p * k
    return h


def independent_bits(views, tokens, h0):
    """Bits when every view is entropy-coded independently."""
    return views * tokens * _f(h0)


def causal_bits(views, tokens, h0, q, geometry_bits=0, error=0, correction_bits=0):
    """Bits under causal cross-view conditioning.

    View 1 is coded fresh.  Each later view codes its non-overlapping
    fraction ``1-q`` fresh, pays ``geometry_bits``, and pays expected
    correction ``q * error * correction_bits`` per token for misaligned
    copies.
    """
    q, e = _f(q), _f(error)
    h0 = _f(h0)
    first = tokens * h0
    per_later = tokens * ((1 - q) * h0 + q * e * _f(correction_bits)) + _f(geometry_bits)
    return first + (views - 1) * per_later


def saving_fraction(views, tokens, h0, q, geometry_bits=0, error=0, correction_bits=0):
    """Fraction of independent bits saved by causal conditioning.

    Negative means conditioning *costs* bits.
    """
    base = independent_bits(views, tokens, h0)
    got = causal_bits(views, tokens, h0, q, geometry_bits, error, correction_bits)
    return (base - got) / base


def breakeven_overlap(tokens, h0, geometry_bits, error=0, correction_bits=0):
    """Overlap q* at which conditioning exactly breaks even per later view.

    Per-token gain of conditioning is q*(H0 - e*c); geometry costs
    G/N per token.  Returns None when e*c >= H0 (conditioning can never
    pay, at any overlap).
    """
    h0, e, c = _f(h0), _f(error), _f(correction_bits)
    gain_per_overlap = h0 - e * c
    if gain_per_overlap <= 0:
        return None
    return _f(geometry_bits) / (tokens * gain_per_overlap)


def effective_overlap(refs):
    """Overlap covered by several references: 1 - prod(1 - q_i * r_i).

    ``refs`` is an iterable of (overlap, reliability) pairs; a reference
    only delivers its overlap where alignment is reliable.
    """
    miss = Fraction(1)
    for q, r in refs:
        miss *= 1 - _f(q) * _f(r)
    return 1 - miss


def net_token_gain(h0, error, correction_bits):
    """Expected bits saved per overlapped token: H0 - e*c (may be < 0)."""
    return _f(h0) - _f(error) * _f(correction_bits)


def gate_threshold(h0, correction_bits):
    """Reliability above which conditioning a token pays.

    If reliability r means the copy is right with probability r
    (error e = 1 - r), conditioning pays iff r > 1 - H0/c.
    """
    return 1 - _f(h0) / _f(correction_bits)


def cumulative_coverage(q, views):
    """Fraction of a scene covered after ``views`` views each seeing a
    fresh fraction ``q`` of what remains unseen: 1 - (1-q)^views."""
    return 1 - (1 - _f(q)) ** views


def coverage_saving(views, tokens, h0, q, geometry_bits=0):
    """Saving when view v's overlap is the scene coverage of the v-1
    already-decoded views, ``1-(1-q)^(v-1)``: later views find more of
    themselves already seen, so the saving grows faster than the
    fixed-q ``(V-1)/V * q`` and tends to ``1 - 1/V``-ish saturation
    bounded by the first view coded fresh."""
    h0 = _f(h0)
    base = independent_bits(views, tokens, h0)
    bits = tokens * h0
    for v in range(2, views + 1):
        qv = cumulative_coverage(q, v - 1)
        bits += tokens * (1 - qv) * h0 + _f(geometry_bits)
    return (base - bits) / base


def order_saving(order, overlap, tokens, h0):
    """Total bits saved (geometry/error free) for a causal decode order.

    ``overlap[i][j]`` is the fraction of view ``i`` copyable from view
    ``j`` alone; against several decoded references the covered fraction
    is 1 - prod(1 - overlap[i][j]).  The first view saves nothing.
    """
    h0 = _f(h0)
    decoded = []
    saved = Fraction(0)
    for i in order:
        if decoded:
            miss = Fraction(1)
            for j in decoded:
                miss *= 1 - _f(overlap[i][j])
            saved += tokens * h0 * (1 - miss)
        decoded.append(i)
    return saved


def best_order(overlap, tokens, h0):
    """Exhaustively best causal order (small view counts) and its saving."""
    n = len(overlap)
    best, best_val = None, None
    for perm in permutations(range(n)):
        val = order_saving(perm, overlap, tokens, h0)
        if best_val is None or val > best_val:
            best, best_val = perm, val
    return best, best_val


def serial_depth(views, conditioned=True):
    """Sequential decode steps: causal conditioning serialises views."""
    return views if conditioned else 1


def census_saving_sign(qs, geometry_bits_list, tokens, h0, error=0, correction_bits=0):
    """Count (q, G) grid cells where conditioning saves / breaks / costs.

    Returns dict with keys 'saves', 'breaks_even', 'costs', 'total',
    judged on a single later view.
    """
    counts = {"saves": 0, "breaks_even": 0, "costs": 0, "total": 0}
    for q in qs:
        for g in geometry_bits_list:
            gain = tokens * _f(q) * net_token_gain(h0, error, correction_bits) - _f(g)
            counts["total"] += 1
            if gain > 0:
                counts["saves"] += 1
            elif gain == 0:
                counts["breaks_even"] += 1
            else:
                counts["costs"] += 1
    return counts
