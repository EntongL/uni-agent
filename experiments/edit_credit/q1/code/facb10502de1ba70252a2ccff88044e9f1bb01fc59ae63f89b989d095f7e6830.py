import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_deg2rad_kernel(X, Y, OUT,
                        total_x, HW,
                        BLOCK_SIZE: tl.constexpr):
    # X, OUT flattened as [total_x] contiguous. Y flattened as [HW] (batch=1, C=1 broadcast).
    # x[i] = X[i]; y broadcast: y_hw = Y[i % HW]
    DEGRAD = 0.017453292519943295  # pi / 180
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_x
    xi = tl.load(X + offs, mask=mask)
    y_hw_idx = offs % HW
    yi = tl.load(Y + y_hw_idx, mask=mask)
    prod = xi * yi
    res = prod * DEGRAD
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        # x shape: [N, C, H, W]; y shape: [1, 1, H, W] broadcast over N and C
        shape = x.shape
        ndim = x.dim()
        # treat as leading dims collapsed * HW where HW = last two dims
        H = shape[-2]
        W = shape[-1]
        HW = H * W
        total_x = x.numel()
        # y broadcast: leading dims of y are 1s; effective y index = last-two-dim flat index
        # x flat index i -> hw = i % HW only valid when x last-two dims align contiguously with y
        # x contiguous [N,C,H,W]: flat i = (((n*C + c)*H + h)*W + w); i % HW = h*W + w. Correct.
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        total_flat = total_x
        grid = (triton.cdiv(total_flat, BLOCK_SIZE),)
        # y contiguous [1,1,H,W] -> flat [HW]; index h*W+w matches i%HW
        y_flat_off = 0
        _mul_deg2rad_kernel[grid](x, y, out, total_flat, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out


def _get_uninitialized_inputs():
    pass
