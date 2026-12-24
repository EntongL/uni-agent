import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, C, R, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // R
    r = pid % R
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    base = X + (row * C + r) * C
    x = tl.load(base + offs_c, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    o = tl.log2(m)
    tl.store(OUT + (row * R + r), o)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, *rest = x.shape
        R = 1
        for s in rest:
            R = R * s
        out = torch.empty((N, 1, *rest), device=x.device, dtype=x.dtype)
        x = x.contiguous()
        BLOCK_C = triton.next_power_of_2(C)
        _max_log2_kernel[(N * R,)](x, out, C, R, BLOCK_C=BLOCK_C)
        return out
