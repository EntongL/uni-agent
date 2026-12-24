import torch
import triton
import triton.language as tl


@triton.jit
def _scale_kernel(x_ptr, out_ptr, N, M, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    flat = tl.load(x_ptr + offs, mask=mask, other=0.0)
    col = (offs % M).to(tl.float32)
    row = (offs // M).to(tl.float32)
    gx = -1.0 + 2.0 * col / (M - 1)
    gy = -1.0 + 2.0 * row / (N - 1)
    result = flat * gx * gy
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        self.grid_shape = grid_shape

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = self.grid_shape[0]
        m = self.grid_shape[1]
        total = n * m
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _scale_kernel[grid](x, out, n, m, total, BLOCK=BLOCK)
        return out
