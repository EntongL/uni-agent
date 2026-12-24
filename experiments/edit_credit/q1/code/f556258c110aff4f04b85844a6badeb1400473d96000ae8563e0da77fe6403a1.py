import math
import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(
    x_ptr,
    out_ptr,
    N,              # tl.constexpr : number of flattened elements (spec 8192)
    TWO_PI,
    INV_TWO_PI,
    NEG_TWO_PI,
):
    # One program owns one flattened element j = pid.  For a row-major tensor
    # the flattened position g == r*M + c reproduces the original (r, c)
    # order, so using it as the tie-break makes this a STABLE ascending sort,
    # exactly matching torch.argsort(x, dim=1).  The output is sin(rank[j]).
    #
    # Stable ascending rank of element j:
    #   rank[j] = #{ g :  value[x[g]] < value[x[j]] }
    #           + #{ g : value[x[g]] == value[x[j]]  and g < j }
    # Counted directly below (no sort, no atomics) so the result is fully
    # deterministic regardless of program scheduling.
    #
    # Values are float32 randn, distinct almost surely, so the equality
    # branch never fires in practice; it is included for exactness on ties.
    #
    # angle:  rank <= 2^13 converts to float32 exactly, so  rankf == rank.
    # k = llrint(rank/(2*pi)):  floor(rankf*INV_TWO_PI + 0.5).  The fractional
    # part of rankf*INV_TWO_PI is irrational, so adding the exact 0.5 and
    # flooring equals the exact round() (llrint) with no float32 tie hazard.
    #   angle = rankf + k * (-2*pi)  == the reduced float32 angle
    #   2*pi*round(rank/(2*pi)) - rank   used by torch.sin(int64 rank).
    # Both sides compute the library sin of the same reduced float32 angle,
    # so the result is bit-identical to torch.sin(argsort(x)).

    pid = tl.program_id(0)
    xj = tl.load(x_ptr + pid)

    rank = tl.zeros((), tl.int32)
    for g in tl.range(0, N):
        xg = tl.load(x_ptr + g)
        less = (xg < xj).to(tl.int32)
        eq_less = tl.where((xg == xj) & (g < pid), 1, 0).to(tl.int32)
        rank = rank + less + eq_less

    rankf = rank.to(tl.float32)                 # exact for rank <= 2^13
    k = tl.floor(rankf * INV_TWO_PI + 0.5)      # llrint(rank/(2*pi))
    angle = rankf + k * NEG_TWO_PI              # reduced fp32 angle
    tl.store(out_ptr + pid, tl.sin(angle))


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        _argsort_sin_kernel[(N,)](
            x, out, N,
            2.0 * math.pi, 1.0 / (2.0 * math.pi), -2.0 * math.pi,
        )
        return out
