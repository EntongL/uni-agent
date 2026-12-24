import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_kernel(
    x_ptr,
    mean_ptr,
    out_ptr,
    B, C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    # Mean over channel dim (dim=1) of the flattened (B, C, H*W) tensor.
    # Output shape: (B, H*W).
    b = tl.program_id(0)
    w = tl.program_id(1)

    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros([BLOCK_SIZE], dtype=x_ptr.dtype.element_ty)
    for c in range(0, C):
        # flattened index = ((b * C + c) * H + h) * W + w
        #   = b*C*H*W + c*H*W + h*W + w
        ptr = x_ptr + b * (C * H * W) + c * (H * W) + offs * W + w
        mask = offs < H
        v = tl.load(ptr, mask=mask)
        acc += v

    mean_val = tl.sum(acc, axis=0) / C
    mean_scalar = tl.load(mean_ptr)
    result = mean_val + mean_scalar

    out_off = b * (H * W) + offs * W + w
    out_mask = offs < H
    tl.store(out_ptr + out_off, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, H * W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(H)
        grid = (B, W)
        _flatten_mean_kernel[grid](
            x,
            self.mean,
            out,
            B, C, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
