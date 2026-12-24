import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_logical_or_kernel(
    X,  # flattened tensor, shape [batch, flattened_size], contiguous
    OUT,  # output tensor, shape [batch, input_dim1]
    batch_size,
    input_dim1,
    flattened_size,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < input_dim1
    a = tl.load(X + b * flattened_size + offs, mask=mask)
    b_ = tl.load(X + b * flattened_size + input_dim1 + offs, mask=mask)
    res = (a != 0) | (b_ != 0)
    tl.store(OUT + b * input_dim1 + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, flattened_size, input_dim1, input_dim2):
        super().__init__()
        self.flatten = nn.Flatten()
        self.flattened_size = flattened_size
        self.input_dim1 = input_dim1
        self.input_dim2 = input_dim2

    def forward(self, x):
        x = self.flatten(x).contiguous()
        batch_size = x.shape[0]
        input_dim1 = self.input_dim1
        flattened_size = self.flattened_size
        out = torch.empty((batch_size, input_dim1), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(max(1, input_dim1))
        _flatten_logical_or_kernel[(batch_size,)](
            x,
            out,
            batch_size,
            input_dim1,
            flattened_size,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
