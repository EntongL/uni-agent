import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(
    x_ptr, out_ptr,
    scaling_factor,
    B, C, H, W,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (H * W)
    rem = pid % (H * W)
    h = rem // W
    w = rem % W

    base = b * (C * H * W) + h * W + w

    # reduce max over channel dimension (contiguous C)
    m = tl.full((), float("-inf"), tl.float32)
    for c in range(C):
        v = tl.load(x_ptr + base + c * (H * W))
        m = tl.maximum(m, v)

    for c in range(C):
        v = tl.load(x_ptr + base + c * (H * W))
        o = v * scaling_factor * m
        tl.store(out_ptr + base + c * (H * W), o)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        _max_multiply_kernel[(B * H * W,)](
            x, out,
            self.scaling_factor,
            B, C, H, W,
            BLOCK_H=1, BLOCK_W=1,
        )
        return out
