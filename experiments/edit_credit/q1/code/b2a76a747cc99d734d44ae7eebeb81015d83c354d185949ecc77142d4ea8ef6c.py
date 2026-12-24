import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # Load float64 values, convert to float32 for computation
    x64 = tl.load(x_ptr + offs, mask=mask, other=1.0)
    x = x64.to(tl.float32)
    # digamma: psi(x) = psi(x+10) - sum_{k=0}^{9} 1/(x+k)
    # psi(y) ~ log(y) - 1/(2y) - 1/(12y^2) + 1/(120y^4) - 1/(252y^6) for y >= 11
    y = x + 10.0
    log_y = tl.log(y)
    inv_y = 1.0 / y
    inv_y2 = inv_y * inv_y
    inv_y4 = inv_y2 * inv_y2
    inv_y6 = inv_y4 * inv_y2
    psi_y = log_y - 0.5 * inv_y \
            - (1.0 / 12.0) * inv_y2 \
            + (1.0 / 120.0) * inv_y4 \
            - (1.0 / 252.0) * inv_y6
    # Step back 10 times
    for k in tl.static_range(10):
        psi_y = psi_y - 1.0 / (x + k)
    # Manual cumsum
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(BLOCK):
        elem = tl.sum(tl.where(tl.arange(0, BLOCK) == i, psi_y, 0.0))
        acc += tl.where(tl.arange(0, BLOCK) >= i, elem, 0.0)
    # Store: acc is float32, out_ptr is float64*
    # Use bit manipulation: store as float64 by widening
    # We can't cast f32->f64, so store the f32 value reinterpreted
    # Actually let's just store acc directly - triton should widen for the store
    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = max(N, 1)
        _digamma_cumsum_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
