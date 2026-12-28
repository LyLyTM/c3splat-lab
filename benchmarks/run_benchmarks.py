"""Benchmark tables for c3splat-lab. Run: PYTHONPATH=. python3 benchmarks/run_benchmarks.py"""

from fractions import Fraction as F
from itertools import permutations

from c3splat_lab import (
    dyadic_entropy, saving_fraction, breakeven_overlap, effective_overlap,
    net_token_gain, gate_threshold, cumulative_coverage, coverage_saving,
    order_saving, census_saving_sign,
)

H0 = dyadic_entropy([F(1, 2), F(1, 4), F(1, 8), F(1, 8)])
N = 1024


def show(title, rows):
    print(f"\n== {title} ==")
    for row in rows:
        print("  " + "  ".join(str(c) for c in row))


show("1. Saving vs overlap q (V=8, geometry/error free): saving = 7q/8",
     [(f"q={q}", saving_fraction(8, N, H0, q),
       f"{float(saving_fraction(8, N, H0, q)):.4f}")
      for q in [F(0), F(1, 8), F(1, 4), F(3, 8), F(1, 2), F(3, 4), F(1)]])

show("2. Saving vs view count V (q=1/4 fixed): saturates at q",
     [(f"V={v}", saving_fraction(v, N, H0, F(1, 4))) for v in (2, 4, 8, 16, 32)])

show("3. Coverage-driven saving (overlap grows with decoded views, q=1/4)",
     [(f"V={v}", coverage_saving(v, N, H0, F(1, 4)),
       f"{float(coverage_saving(v, N, H0, F(1, 4))):.4f}")
      for v in (2, 4, 8, 16, 32)])

show("4. Geometry side-info cost G: breakeven overlap and saving at q=1/4, V=8",
     [(f"G={g}", f"q*={breakeven_overlap(N, H0, g)}",
       saving_fraction(8, N, H0, F(1, 4), g)) for g in (0, 64, 224, 448, 896)])

show("5. Misalignment error e (correction c=4 bits): net gain per overlapped token",
     [(f"e={e}", net_token_gain(H0, e, 4),
       f"q*(G=224)={breakeven_overlap(N, H0, 224, e, 4)}")
      for e in [F(0), F(1, 8), F(1, 4), F(7, 16), F(1, 2)]])

show("6. Reliability gating (threshold r > 9/16 for c=4)",
     [("threshold", gate_threshold(H0, 4)),
      ("ungated gain/token", F(1, 8)), ("gated gain/token", F(7, 16))])

show("7. Effective overlap vs number of references (each q=1/4, r=1)",
     [(f"refs={k}", effective_overlap([(F(1, 4), F(1))] * k)) for k in range(1, 7)])

show("8. Cumulative scene coverage (q=1/4 per view)",
     [(f"V={v}", cumulative_coverage(F(1, 4), v)) for v in (1, 2, 4, 8, 16)])

ov = [[F(0) if i == j else F(1, 2) ** abs(i - j) for j in range(4)] for i in range(4)]
vals = sorted((order_saving(p, ov, N, H0), p) for p in permutations(range(4)))
show("9. Causal order on a 4-view line (overlap (1/2)^distance), bits saved",
     [("best", vals[-1][1], vals[-1][0]), ("sequential", (0, 1, 2, 3),
       order_saving((0, 1, 2, 3), ov, N, H0)),
      ("worst", vals[0][1], vals[0][0]),
      ("distinct savings over 24 orders", len({v for v, _ in vals}))])

qs = [F(i, 8) for i in range(9)]
gs = [0, 112, 224, 448, 896, 1792]
show("10. Census: (q, G) grid sign of conditioning gain, one later view",
     [("error-free", census_saving_sign(qs, gs, N, H0)),
      ("e=1/4, c=4", census_saving_sign(qs, gs, N, H0, error=F(1, 4),
                                        correction_bits=4))])
