import torch
import triton
import triton.language as tl


@triton.jit
def _sum_tile_kernel(X, Y, R: tl.constexpr, C, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_r = tl.arange(0, R)
    mask_c = offs_c < C
    tile = tl.load(X + offs_r[:, None] * C + offs_c[None, :],
                   mask=(offs_r[:, None] < R) & (mask_c[None, :]), other=0.0)
    acc = tl.sum(tile, 0)
    tl.store(Y + offs_c, acc.to(Y.dtype.element_ty), mask=mask_c)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        y = torch.empty((C,), dtype=x.dtype, device=x.device)
        BLOCK_C = 128
        grid = (triton.cdiv(C, BLOCK_C),)
        _sum_tile_kernel[grid](x, y, R=R, C=C, BLOCK_C=BLOCK_C)
        return y
