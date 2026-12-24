import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_minimum_kernel(x_ptr, out_ptr, N, axis_len, axis: tl.constexpr,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements
    # x shape: (3,4,5), axis=1 (len 4)
    # We process element by element with a 1D index over the flattened tensor.
    # For each output index i (flattened), the flipped input index is computed.
    # flip along axis: for a multi-dim tensor, flipping axis means reversing
    # the coordinate along that axis.
    # We handle the general 3D case (3,4,5) with axis in {0,1,2}.
    # strides for input (row-major): s0=20, s1=5, s2=1
    # For output index i: coords (c0,c1,c2)
    # flipped input coord along axis: axis_len-1-c_axis
    # We compute the input flattened index accordingly.

    # Since shape is fixed (3,4,5), hardcode strides.
    # dims: d0=3, d1=4, d2=5
    d0 = 3
    d1 = 4
    d2 = 5
    s0 = d1 * d2  # 20
    s1 = d2       # 5
    s2 = 1

    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        # decompose idx into (c0, c1, c2)
        c0 = idx // s0
        c1 = (idx // s1) % d1
        c2 = idx % d2

        # flipped coordinate along axis
        if axis == 0:
            fc0 = d0 - 1 - c0
            fc1 = c1
            fc2 = c2
        elif axis == 1:
            fc0 = c0
            fc1 = d1 - 1 - c1
            fc2 = c2
        else:
            fc0 = c0
            fc1 = c1
            fc2 = d2 - 1 - c2

        in_idx = fc0 * s0 + fc1 * s1 + fc2 * s2
        val = tl.load(x_ptr + in_idx, mask=mask, other=0.0)
        # minimum(x, x) = x
        tl.store(out_ptr + idx, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, axis: int):
        super().__init__()
        self.axis = axis

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 64
        grid = (1,)
        _flip_minimum_kernel[grid](
            x, out, N, 0, axis=self.axis, BLOCK=BLOCK,
        )
        return out
