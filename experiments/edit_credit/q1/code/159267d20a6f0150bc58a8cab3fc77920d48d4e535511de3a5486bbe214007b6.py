import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, D0, D2, D3, D, BLOCK_SIZE: tl.constexpr):
    # Each program handles one output element at flat index p = (b*D2 + k)*D3 + j.
    # Reduction is over dim=1 (contiguous, length D). The 128 values form a
    # contiguous run of length D starting at X[p0 * D] where p0 = p // D.
    pid = tl.program_id(0)
    p0 = pid // D
    rem = pid - p0 * D
    base = p0 * D + rem
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    x = tl.load(X + base + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, axis=0)
    r = tl.log2(m)
    # output flat index: ((b*D2 + k)*D3 + j) where (b,k,j) = (rem//D23, (rem//D3)%D2, rem%D3)
    b = rem // (D2 * D3)
    kj = rem - b * D2 * D3
    k = kj // D3
    j = kj - k * D3
    o = (b * D2 + k) * D3 + j
    tl.store(OUT + o, r)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        d0, d1, d2, d3 = x.shape
        out = torch.empty((d0, 1, d2, d3), dtype=x.dtype, device=x.device)
        n_out = d0 * d2 * d3
        BLOCK_SIZE = triton.next_power_of_2(d1)
        _max_log2_kernel[(n_out,)](
            x, out, d0, d2, d3, d1, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
