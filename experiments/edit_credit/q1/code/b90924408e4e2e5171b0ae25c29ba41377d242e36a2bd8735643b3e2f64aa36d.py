import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Y, M, N, C, BLOCK_N: tl.constexpr):
    # 3-D contiguous x of shape (B, N, C). torch.erf(x) then torch.any(dim=1).
    # Each output element y[b, c] OR-reduces x[b, :, c] over the N axis (stride C).
    # erf(0) == 0 exactly, so torch.any(erf(x)) is a clean boolean of
    # "the row along dim=1 contains any nonzero-erf element".
    row = tl.program_id(0)  # b * C + c
    b = row // C
    c = row % C
    base = (b.to(tl.int64) * N + c) * C

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    # stride-C gather along the dim=1 axis
    x = tl.load(X + base + offs * C, mask=mask, other=0.0)
    ex = tl.erf(x)
    any_true = tl.max(tl.where(mask, (ex != 0.0).to(tl.int32), 0)) > 0

    tl.store(Y + row, any_true)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N, C = x.shape
        out = torch.empty((B, C), device=x.device, dtype=torch.bool)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (B * C,)
        _erf_any_kernel[grid](x, out, B, N, C, BLOCK_N=BLOCK_N)
        return out
