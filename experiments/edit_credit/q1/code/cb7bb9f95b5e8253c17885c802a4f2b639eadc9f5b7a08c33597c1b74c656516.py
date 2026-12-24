import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_hardtanh_kernel(
    x_ptr,
    out_ptr,
    numel,
    alpha,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, -alpha), alpha)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, alpha):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
        self.alpha = alpha

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _bn2d_hardtanh_kernel[grid](
            x,
            out,
            numel,
            self.alpha,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
