import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # Load float64, immediately convert to float32
    x64 = tl.load(x_ptr + offs, mask=mask, other=1.0)
    x = x64.to(tl.float32)
    # digamma: psi(x) = psi(x+10) - sum_{k=0}^{9} 1/(x+k)
    # psi(y) ~ log(y) - 1/(2y) - 1/(12y^2) + 1/(120y^4) - 1/(252y^6) for y >= 11
    y = x + tl.full([BLOCK], 10.0, tl.float32)
    one = tl.full([BLOCK], 1.0, tl.float32)
    log_y = tl.log(y)
    inv_y = one / y
    inv_y2 = inv_y * inv_y
    inv_y4 = inv_y2 * inv_y2
    inv_y6 = inv_y4 * inv_y2
    psi_y = log_y - tl.full([BLOCK], 0.5, tl.float32) * inv_y \
            - tl.full([BLOCK], 1.0/12.0, tl.float32) * inv_y2 \
            + tl.full([BLOCK], 1.0/120.0, tl.float32) * inv_y4 \
            - tl.full([BLOCK], 1.0/252.0, tl.float32) * inv_y6
    # Step back 10 times
    for k in tl.static_range(10):
        psi_y = psi_y - one / (x + tl.full([BLOCK], float(k), tl.float32))
    # Manual cumsum using where/sum
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(BLOCK):
        elem = tl.sum(tl.where(tl.arange(0, BLOCK) == i, psi_y, tl.zeros([BLOCK], tl.float32)))
        acc += tl.where(tl.arange(0, BLOCK) >= i, elem, tl.zeros([BLOCK], tl.float32))
    tl.store(out_ptr + offs, acc.to(tl.float64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = max(N, 1)
        _digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
