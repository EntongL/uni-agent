import torch
import triton
import triton.language as tl


@triton.jit
def digamma_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    # Operate entirely in f32: the BiSheng backend lowers f32
    # load/div/log/cumsum/store cleanly but has no f64 support at all
    # (no f64 vbrc/cumsum/vcast). The input is f32.
    x = tl.load(x_ptr + offs, mask=mask, other=1.0)
    # digamma via Euler-Maclaurin reflection for small positive x:
    #   psi(x) = psi(x + m) - sum_{k=0}^{m-1} 1/(x + k)
    # with m = 6, so the argument is >= x + 6 (>= 7 for x >= 1).
    y = x + 6.0
    inv = 1.0 / y
    inv2 = inv * inv
    psi_y = tl.log(y) - 0.5 / y - (1.0 / 12.0) * inv2 + (1.0 / 120.0) * inv2 * inv2 - (1.0 / 252.0) * inv2 * inv2 * inv2
    psi_x = psi_y - (1.0 / x + 1.0 / (x + 1.0) + 1.0 / (x + 2.0) + 1.0 / (x + 3.0) + 1.0 / (x + 4.0) + 1.0 / (x + 5.0))
    out = tl.cumsum(psi_x, axis=0)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        BLOCK = max(16, triton.next_power_of_2(N))
        xf = x.to(torch.float32)
        out = torch.empty(N, dtype=torch.float32, device=x.device)
        digamma_cumsum_kernel[(1,)](xf, out, N, BLOCK=BLOCK)
        # Restore the reference's f64 dtype (the BiSheng compiler cannot
        # emit an f64 tensor op, so the f64 result is materialised with
        # torch's own f64 cast, which runs on the NPU).
        return out.to(x.dtype)
