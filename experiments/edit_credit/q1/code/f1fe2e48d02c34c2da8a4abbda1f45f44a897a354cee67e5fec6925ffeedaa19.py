import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X_ptr,
    Y_ptr,
    B,
    C,
    L,
    Lp,
    M,
    KS,
    S,
    P,
    D,
    BLOCK_L: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    base = X_ptr + (pid_b * C + pid_c) * L
    ybase = Y_ptr + (pid_b * C + pid_c) * Lp

    for start in tl.range(0, L, BLOCK_L):
        offs_l = start + tl.arange(0, BLOCK_L)
        mask = offs_l < L

        vals = tl.full([BLOCK_L], float("-inf"), dtype=tl.float32)
        for k in tl.static_range(KS):
            in_pos = offs_l * S + k * D - P
            in_mask = mask & (in_pos >= 0) & (in_pos < L)
            in_val = tl.load(base + in_pos, mask=in_mask, other=float("-inf"))
            in_val = tl.sqrt(in_val)
            vals = tl.maximum(vals, in_val)

        tl.store(ybase + offs_l, vals, mask=mask)


def _maxpool1d_sqrt(x, kernel_size, stride, padding, dilation):
    B, C, L = x.shape
    Lp = (L + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    out = torch.empty((B, C, Lp), device=x.device, dtype=x.dtype)
    BLOCK_L = 64
    grid = (B, C, triton.cdiv(Lp, BLOCK_L))
    _sqrt_maxpool1d_kernel[grid](
        x, out,
        B, C, L, Lp, Lp,
        kernel_size, stride, padding, dilation,
        BLOCK_L=BLOCK_L,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        return _maxpool1d_sqrt(x, self.kernel_size, self.stride,
                               self.padding, self.dilation)
