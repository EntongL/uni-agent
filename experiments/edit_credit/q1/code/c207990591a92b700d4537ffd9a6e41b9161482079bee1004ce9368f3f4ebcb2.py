import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # Compute digamma for each element, then a sequential prefix sum.
    # tl.cumsum is unavailable for f64 on this backend, so accumulate in a loop.
    for i in range(0, BLOCK):
        idx = tl.full([1], i, dtype=tl.int32)
        if idx < n:
            x = tl.load(x_ptr + idx)
            inv = 1.0 / x
            inv2 = inv * inv
            psi = tl.log(x) - 0.5 * inv - (1.0 / 12.0) * inv2 \
                + (1.0 / 120.0) * inv2 * inv2 \
                - (1.0 / 252.0) * inv2 * inv2 * inv2 \
                + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
            if i == 0:
                acc = psi
            else:
                acc = acc + psi
            tl.store(out_ptr + idx, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
