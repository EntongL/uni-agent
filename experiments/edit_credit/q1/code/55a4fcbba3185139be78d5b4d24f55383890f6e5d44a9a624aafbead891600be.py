import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_softplus_kernel(x_ptr, out_ptr, n_elements, beta, threshold, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.math.rsqrt(x)
    # PyTorch Softplus semantics: if beta*y > threshold, return threshold;
    # else return log1p(exp(beta*y)) / beta
    by = beta * y
    sp = tl.log(1.0 + tl.exp(by)) / beta
    val = tl.where(by > threshold, threshold, sp)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, beta, threshold):
        super().__init__()
        self.beta = beta
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _rsqrt_softplus_kernel[grid](
            x, out, n_elements, self.beta, self.threshold, BLOCK=BLOCK
        )
        return out
