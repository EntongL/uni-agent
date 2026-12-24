import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_relu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    xf = x.to(tl.float32)
    # finite iff (x * 0.0) == 0.0 ; infinity gives nan (0*inf), nan stays nan
    finite = (xf * 0.0) == 0.0
    isinf = ~finite
    val = tl.where(isinf, 1.0, 0.0)
    val = tl.maximum(val, 0.0)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isinf_relu_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
