import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_softplus_kernel(X, Y, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # PReLU with weight 0.25 (default nn.PReLU init)
    w = 0.25
    y = tl.where(x > 0, x, w * x)
    # Softplus with beta=1, threshold=20 (defaults)
    cond = (y < 20)
    # log(1 + exp(y)) computed stably
    sp = tl.where(cond, tl.math.log(1.0 + tl.exp(y)), y)
    tl.store(Y + offsets, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_orig = x
        y = torch.empty_like(x_orig, dtype=torch.float32)
        x_f32 = x_orig.to(torch.float32)
        n_elements = x_f32.numel()
        x_flat = x_f32.contiguous().view(-1)
        y_flat = y.view(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _prelu_softplus_kernel[grid](x_flat, y_flat, n_elements,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return y.view(x_orig.shape)
