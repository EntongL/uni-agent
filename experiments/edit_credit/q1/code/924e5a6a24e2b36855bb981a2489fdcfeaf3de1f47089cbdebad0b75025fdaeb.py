import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_ge_kernel(X, Y, OUT,
                        R, C,
                        BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r_off = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    r_mask = r_off < R
    c_mask = c_off < C
    xv = tl.load(X + r_off, mask=r_mask, other=float('inf'))  # column vector of length BLOCK_R
    yv = tl.load(Y + c_off, mask=c_mask, other=float('-inf'))  # row vector of length BLOCK_C
    xv_b = xv[:, None]
    yv_b = yv[None, :]
    ge = xv_b >= yv_b
    out_off = (r_off[:, None] * C + c_off[None, :])
    mask2d = r_mask[:, None] & c_mask[None, :]
    tl.store(OUT + out_off, ge, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, meshgrid_dim):
        super().__init__()
        self.input_dim = input_dim
        self.meshgrid_dim = meshgrid_dim

    def forward(self, x, y):
        R = x.numel()
        C = y.numel()
        out = torch.empty((R, C), device=x.device, dtype=torch.bool)
        BLOCK_R = 16
        BLOCK_C = 16
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _meshgrid_ge_kernel[grid](x, y, out, R, C,
                                  BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
