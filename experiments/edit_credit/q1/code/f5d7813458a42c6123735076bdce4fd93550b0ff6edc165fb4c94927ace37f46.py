import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # Compute digamma for each element, then a running (inclusive) cumsum.
    # tl.cumsum is not supported for f64 on this backend, so we do the
    # prefix sum with a sequential loop over the (small) block.
    acc = tl.zeros((1,), dtype=tl.float64)
    for i in range(0, BLOCK):
        mask = i < n
        x = tl.load(x_ptr + i, mask=mask, other=0.0).to(tl.float64)
        # digamma via Euler-Maclaurin expansion (valid for x >= 1)
        inv = 1.0 / x
        psi = tl.log(x) - 0.5 * inv
        inv2 = inv * inv
        term = inv2
        psi -= (1.0 / 12.0) * term
        term *= inv2
        psi += (1.0 / 120.0) * term
        term *= inv2
        psi -= (1.0 / 252.0) * term
        term *= inv2
        psi += (1.0 / 240.0) * term
        term *= inv2
        psi -= (1.0 / 132.0) * term
        # masked elements contribute 0 to the running sum
        psi = tl.where(mask, psi, 0.0)
        acc += psi
        tl.store(out_ptr + i, tl.sum(acc), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = max(16, triton.next_power_of_2(n))
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
