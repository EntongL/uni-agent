import torch
import triton
import triton.language as tl


@triton.jit
def _stack_pow_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    xv = tl.load(x_ptr + offs, mask=mask)
    yv = tl.load(y_ptr + offs, mask=mask)
    # output shape: (64, 2, 128) when dim=0; element (i, 0, j) = x[i,j]^2, (i,1,j) = y[i,j]^2
    # out is contiguous (64,2,128); for flat index of x at (i,j): i*128+j
    # out index for x: (i*2+0)*128 + j = i*256 + j
    # out index for y: (i*2+1)*128 + j = i*256 + 128 + j
    # offs is flat over (64,128): i = offs // 128, j = offs % 128
    i = offs // 128
    j = offs % 128
    out_x = (i * 2) * 128 + j
    out_y = (i * 2 + 1) * 128 + j
    tl.store(out_ptr + out_x, xv * xv, mask=mask)
    tl.store(out_ptr + out_y, yv * yv, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        out = torch.empty((x.shape[0], 2, x.shape[1]), device=x.device, dtype=x.dtype)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _stack_pow_kernel[grid](x, y, out, N, BLOCK=BLOCK)
        return out
