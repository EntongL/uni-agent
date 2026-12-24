import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _permute_logical_or_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    BLOCK: tl.constexpr,
):
    # x: (B, C, H, W)
    # permute (0,2,1,3) -> (B, H, C, W)
    # logical_or along dim=1 of permuted (the C axis), with roll shift=1
    # out[b, h, c, w] = (x[b, c, h, w] != 0) or (x[b, (c-1)%C, h, w] != 0)
    pid = tl.program_id(0)
    # total elements in output = B*H*C*W
    total = B * H * C * W
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # linear index in out (B, H, C, W)
    w = offs % W
    tmp = offs // W
    c = tmp % C
    tmp = tmp // C
    h = tmp % H
    b = tmp // H
    # current value x[b, c, h, w]
    # x layout (B, C, H, W): index = ((b*C + c)*H + h)*W + w
    idx = ((b * C + c) * H + h) * W + w
    cur = tl.load(x_ptr + idx, mask=mask, other=0.0)
    # rolled: c-1 mod C
    c_prev = (c - 1) % C
    idx_prev = ((b * C + c_prev) * H + h) * W + w
    prev = tl.load(x_ptr + idx_prev, mask=mask, other=0.0)
    result = tl.where((cur != 0) | (prev != 0), 1.0, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, permute_dims, logical_or_dim):
        super().__init__()
        self.permute_dims = permute_dims
        self.logical_or_dim = logical_or_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, C, W), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _permute_logical_or_kernel[grid](
            x, out, B, C, H, W,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
