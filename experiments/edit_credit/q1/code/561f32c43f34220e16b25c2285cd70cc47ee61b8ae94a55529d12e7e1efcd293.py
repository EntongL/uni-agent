import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, D0, D1, D2, D3, BLOCK_SIZE: tl.constexpr):
    # Reduce max over dim=1 (contiguous, length D1) for x of shape [D0, D1, D2, D3].
    # Each program handles one (b, k, j) output element and reduces the D1
    # contiguous values along dim=1.  Grid = (D0*D2, D3); both dims <= 65535.
    pid_bk = tl.program_id(0)
    pid_j = tl.program_id(1)

    b = pid_bk // D2
    k = pid_bk - b * D2
    xbase = (b * D1 + k) * D3 + pid_j
    obase = (b * D2 + k) * D3 + pid_j

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D1
    xv = tl.load(X + xbase + offs * D3, mask=mask, other=float("-inf"))
    m = tl.max(xv, axis=0)
    r = tl.log2(m)
    tl.store(OUT + obase, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        d0, d1, d2, d3 = x.shape
        out = torch.empty((d0, 1, d2, d3), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(d1)
        grid = (d0 * d2, d3)
        _max_log2_kernel[grid](x, out, d0, d1, d2, d3, BLOCK_SIZE=BLOCK_SIZE)
        return out
