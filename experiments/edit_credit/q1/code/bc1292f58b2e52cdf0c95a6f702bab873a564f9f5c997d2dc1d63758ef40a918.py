import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_cumsum_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros([1], dtype=tl.float64)
    for i in range(0, BLOCK):
        idx = tl.full([1], i, dtype=tl.int32)
        valid = idx < n
        x = tl.load(x_ptr + idx, mask=valid, other=1.0)
        logx = tl.log(x)
        # reciprocal via exp(-log(x)) to avoid the f64 reciprocal op
        inv = tl.exp(-logx)
        inv2 = inv * inv
        psi = logx - 0.5 * inv - (1.0 / 12.0) * inv2 \
            + (1.0 / 120.0) * inv2 * inv2 \
            - (1.0 / 252.0) * inv2 * inv2 * inv2 \
            + (1.0 / 240.0) * inv2 * inv2 * inv2 * inv2
        acc = tl.where(valid, acc + psi, acc)
        tl.store(out_ptr + idx, acc, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = triton.next_power_of_2(n)
        _digamma_cumsum_kernel[(1,)](x, out, n, BLOCK=BLOCK)
        return out
