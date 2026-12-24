import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    N, D, C,
    DIVISOR,
    ITER,
    BLOCK: tl.constexpr,
):
    num = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for k in range(0, ITER):
        start = (pid0 + k * num) * BLOCK
        if start < N * D:
            offs = start + tl.arange(0, BLOCK)
            mask = offs < N * D
            r = offs % D
            b = offs // D
            c = r // D
            dd = r % D
            val = tl.load(x_ptr + offs, mask=mask, other=0.0) / DIVISOR
            tl.store(out_ptr + b * C * D + c * D + dd, val, mask=mask)
    for k in range(0, ITER):
        start = (pid0 + k * num) * BLOCK
        if start < C * D:
            offs = start + tl.arange(0, BLOCK)
            mask = offs < C * D
            b = offs // D
            cc = (offs % D) // D
            dd = offs % D
            if cc >= N:
                if cc < N + (C - N):
                    val = tl.load(t1_ptr + (cc - N))
                else:
                    val = tl.load(t2_ptr + (cc - (N + (C - N))))
                tl.store(out_ptr + b * C * D + cc * D + dd, val, mask=mask)


def _pow2_atleast(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, N, H, W = x.shape
        C = self.channels
        D = H * W
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        grid = (256,)
        BLOCK = 8192
        ITER = _pow2_atleast((C * D) // (256 * BLOCK) + 1)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            N, D, C,
            self.divisor,
            ITER,
            BLOCK=BLOCK,
        )
        return out
