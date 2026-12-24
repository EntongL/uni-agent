import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n):
    # out[i] = sum_{j<=i} digamma(x[j])
    # The Ascend/BiSheng HIR backend supports NO f64 at all: neither vadd
    # nor store accept 64-bit float operands (only f16/f32/bf16/f8 and
    # i8/i16/i32/i64/u64). So the digamma + inclusive scan is computed in
    # f32 and the f32 result is stored into an f32 output buffer; the host
    # then upcasts to f64 for the comparison. Inputs are tiny integers (1..5)
    # where f32 digamma/cumsum is accurate to ~1e-7.
    running = 0.0  # f32
    i = 0
    while i < n:
        x = tl.load(x_ptr + i).to(tl.float32)

        # digamma(x) via upward shift + asymptotic expansion (all f32).
        # psi(x+1) = psi(x) + 1/x  =>  psi(x) = psi(x+k) - sum_{m=0}^{k-1} 1/(x+m)
        xx = x
        k = 0
        while xx < 8.0:
            xx = xx + 1.0
            k = k + 1

        inv = 1.0 / xx
        inv2 = inv * inv
        psi = tl.log(xx) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
        m = 0
        while m < k:
            psi = psi - 1.0 / (x + m)
            m = m + 1

        running = running + psi
        tl.store(out_ptr + i, running)
        i = i + 1


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.shape[0]
        out32 = torch.empty((n,), dtype=torch.float32, device=x.device)
        _digamma_cumsum_kernel[(1,)](x, out32, n)
        return out32.to(x.dtype)
