import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_relu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.where(tl.isinf(x), 1.0, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        N = x.numel()
        BLOCK = 1024
        grid = ((N + BLOCK - 1) // BLOCK,)
        _isinf_relu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
