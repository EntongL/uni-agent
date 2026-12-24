import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros([1], dtype=tl.float32)
    for i in range(0, BLOCK):
        idx = tl.full([1], i, dtype=tl.int32)
        valid = idx < n
        x = tl.load(x_ptr + idx, mask=valid, other=1.0)
        # shift up by recurrence: psi(x) = psi(x+M) - sum_{k=0}^{M-1} 1/(x+k)
        s = tl.zeros([1], dtype=tl.float32)
        for k in range(0, 16):
            s = s + 1.0 / (x + k)
        y = x + 16.0
        inv = 1.0 / y
        inv2 = inv * inv
        psi = tl.log(y) - 0.5 * inv - (1.0 / 12.0) * inv2 \
            + (1.0 / 120.0) * inv2 * inv2 \
            - (1.0 / 252.0) * inv2 * inv2 * inv2 \
            + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2 \
            - (5.0 / 660.0) * inv2 * inv2 * inv2 * inv2 * inv2
        psi = psi - s
        acc = acc + psi
        tl.store(out_ptr + idx, acc, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.to(torch.float32)
        out = torch.empty_like(xf)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        _digamma_cumsum_kernel[(1,)](xf, out, n, BLOCK=BLOCK)
        return out.to(x.dtype)
