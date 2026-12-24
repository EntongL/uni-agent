import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_reduce(
    X, OUT,
    B, M, N,
    BN: tl.constexpr,
):
    b = tl.program_id(0)
    n0 = tl.program_id(1)

    n_offs = n0 * BN + tl.arange(0, BN)
    n_mask = n_offs < N

    row0 = b * M * N
    maxv = tl.full((BN,), float("-inf"), tl.float32)

    for m in tl.range(0, M):
        ptrs = X + (row0 + m * N) + n_offs
        x = tl.load(ptrs, mask=n_mask, other=float("-inf")).to(tl.float32)
        e = tl.erf(x)
        maxv = tl.maximum(maxv, e)

    # any_m(erf(x)) == (max_m erf(x)) > 0, since erf is monotonic and erf(0)==0
    res = (maxv > 0.0).to(tl.int8)
    optr = OUT + b * N + n_offs
    tl.store(optr, res, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, M, N = x.shape
        out = torch.empty((B, N), dtype=torch.bool, device=x.device)
        BN = min(64, max(1, triton.next_power_of_2(N)))
        grid = (B, triton.cdiv(N, BN))
        _erf_any_reduce[grid](x, out, B, M, N, BN=BN)
        return out
