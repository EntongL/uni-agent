import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, Out, N,
                     max_value, log_base_inv,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    mx = tl.maximum(x, max_value)
    q = mx * log_base_inv
    res = tl.log2(q)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, max_value, log_base):
        super().__init__()
        self.input_size = input_size
        self.max_value = float(max_value)
        self.log_base = float(log_base)
        self._lb_inv = 1.0 / float(log_base)

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        xflat = x.reshape(-1)
        oflat = out.reshape(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _max_log2_kernel[grid](
            xflat, oflat, n,
            self.max_value, self._lb_inv,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
