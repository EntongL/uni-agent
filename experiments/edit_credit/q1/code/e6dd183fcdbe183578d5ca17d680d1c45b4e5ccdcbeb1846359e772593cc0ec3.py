import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_add_kernel(x_ptr, p_ptr, out_ptr,
                           R, C,
                           BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    r_mask = r < R
    c_mask = c < C
    mask = r_mask[:, None] & c_mask[None, :]

    offs = r[:, None] * C + c[None, :]
    x = tl.load(x_ptr + offs, mask=mask)
    # LeakyReLU with negative_slope=0.01
    y = tl.where(x > 0, x, x * 0.01)
    # parameter is a vector over columns, broadcast across rows
    p = tl.load(p_ptr + c, mask=c_mask)
    y = y + p[None, :]
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.parameter = nn.Parameter(torch.randn(in_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        R, C = x.shape
        BLOCK_R = 16
        BLOCK_C = 64
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _leaky_relu_add_kernel[grid](x, self.parameter, out, R, C,
                                     BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        return out
