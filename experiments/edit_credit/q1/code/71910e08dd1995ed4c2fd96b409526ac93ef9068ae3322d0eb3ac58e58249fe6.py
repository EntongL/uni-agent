import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr,
                    C, N,
                    BLOCK_SIZE: tl.constexpr):
    """
    x has shape (B, C, N). Compute erf(x) elementwise, then torch.any along dim=1.

    The reference does `torch.erf(x)` (float) then `torch.any(x, dim=1)`.  torch.any
    on a float tensor tests `!= 0` (not `> 0`), so out[b, c] = OR over n of
    (erf(x[b, c, n]) != 0).  Because |a| == 0 is equivalent to a == 0 (and handles
    -0.0 correctly), this is exactly OR of (|erf| > 0).

    Each program handles one (b, c) output element and loops over the N axis.
    """
    b = tl.program_id(0)
    c = tl.program_id(1)

    base = (b * C + c) * N
    acc = tl.zeros((), dtype=tl.int32)

    offs = tl.arange(0, BLOCK_SIZE)
    for start in tl.range(0, N, BLOCK_SIZE):
        idx = start + offs
        mask = idx < N
        x = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
        e = tl.erf(x)
        # float any semantics: nonzero == (|e| > 0), robust to -0.0
        pos = (tl.abs(e) > 0.0).to(tl.int32)
        acc = acc + tl.sum(pos, 0)

    result = (acc > 0).to(tl.int8)
    tl.store(out_ptr + b * C + c, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, N = x.shape

        BLOCK_SIZE = triton.next_power_of_2(N)
        out = torch.empty((B, C), dtype=torch.bool, device=x.device)

        grid = (B, C)
        _erf_any_kernel[grid](x, out, C, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
