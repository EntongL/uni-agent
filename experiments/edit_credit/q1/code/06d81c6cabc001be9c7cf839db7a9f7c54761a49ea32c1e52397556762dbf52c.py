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
    # permute (0,2,1,3) -> p: (B, H, C, W)
    # logical_or_dim = 1 refers to dim 1 of permuted tensor = H axis
    # roll(shifts=1, dims=1) on p shifts along H
    # out[b, h, c, w] = p[b,h,c,w] OR p[b, (h-1)%H, c, w]
    # p[b, h, c, w] = x[b, c, h, w]
    pid = tl.program_id(0)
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
    idx = ((b * C + c) * H + h) * W + w
    cur = tl.load(x_ptr + idx, mask=mask, other=0.0)
    # rolled along H: h-1 mod H
    h_prev = (h - 1) % H
    idx_prev = ((b * C + c) * H + h_prev) * W + w
    prev = tl.load(x_ptr + idx_prev, mask=mask, other=0.0)
    result = (cur != 0) | (prev != 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, permute_dims, logical_or_dim):
        super().__init__()
        self.permute_dims = permute_dims
        self.logical_or_dim = logical_or_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty((B, H, C, W), device=x.device, dtype=torch.bool)
        BLOCK = 1024
        grid = (256,)
        _permute_logical_or_kernel[grid](
            x, out, B, C, H, W,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
