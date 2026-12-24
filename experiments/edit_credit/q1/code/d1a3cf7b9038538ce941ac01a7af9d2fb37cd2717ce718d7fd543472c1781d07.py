import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(
    X,  # input tensor, shape [batch, C, H, W], contiguous
    OUT,  # output tensor, shape [batch, input_dim1]
    batch,
    C,
    H,
    W,
    input_dim1,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < input_dim1

    # Inverse of nn.Flatten(): flatten index i -> (c, h, w) with HW = H * W.
    HW = H * W
    c = offs // HW
    r = offs % HW
    h = r // W
    w = r % W
    in_off = b * (C * HW) + c * HW + h * W + w

    a = tl.load(X + in_off, mask=mask)
    b_ = tl.load(X + in_off + input_dim1, mask=mask)
    res = (a != 0) | (b_ != 0)
    tl.store(OUT + b * input_dim1 + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.flattened_size = flattened_size
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        x = x.contiguous()
        batch, C, H, W = x.shape
        input_dim1 = self.input_dim1
        out = torch.empty((batch, input_dim1), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(input_dim1)
        _flatten_logical_or_kernel[(batch,)](
            x,
            out,
            batch,
            C,
            H,
            W,
            input_dim1,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
