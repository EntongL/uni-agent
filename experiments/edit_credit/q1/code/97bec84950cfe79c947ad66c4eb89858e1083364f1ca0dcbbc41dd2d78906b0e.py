import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

# log2 of the largest finite float32 magnitude.  A real product P overflows
# float32 to +/-inf exactly when log2(|P|) exceeds this boundary.
_LOG2_F32_MAX = math.log2(torch.finfo(torch.float32).max)  # ~= 127.99999994


@triton.jit
def _prod_isinf_kernel(X, OUT,
                       M, N,
                       THRESH,
                       BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    # Sum log2(|v|) over the whole row.  log2(|prod|) = sum_i log2(|v_i|).
    # Masked-out lanes load other=1.0 so log2(1.0)=0 contributes nothing.
    # A genuine zero factor yields log2(0)=-inf, keeping the sum non-overflowing
    # (a zero factor makes the exact product 0, never inf) -- correct for isinf.
    total_log2 = tl.zeros((), dtype=tl.float32)
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=1.0)
        lz = tl.log2(tl.abs(vals))
        total_log2 += tl.sum(lz, 0)
    # Product is infinite iff its magnitude overflowed float32.
    is_inf = total_log2 > THRESH
    tl.store(OUT + row, is_inf)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.M = tensor_shape[0]
        self.N = tensor_shape[1]

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=torch.bool)
        BLOCK_N = min(triton.next_power_of_2(N), 1024)
        _prod_isinf_kernel[(M,)](x, out, M, N, _LOG2_F32_MAX, BLOCK_N=BLOCK_N)
        return out
