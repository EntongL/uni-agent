import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gather_kernel(x_ptr, indices_ptr, out_ptr,
                        input_dim, index_dim,
                        power: tl.constexpr,
                        BLOCK_I: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row * input_dim
    idx_row = indices_ptr + row * index_dim
    out_row = out_ptr + row * index_dim

    for i0 in range(0, index_dim, BLOCK_I):
        i_off = i0 + tl.arange(0, BLOCK_I)
        i_mask = i_off < index_dim
        idx = tl.load(idx_row + i_off, mask=i_mask, other=0)
        x_val = tl.load(x_row + idx, mask=i_mask, other=0.0)
        result = tl.full([BLOCK_I], 1.0, dtype=x_val.dtype)
        for _ in range(0, power):
            result = result * x_val
        tl.store(out_row + i_off, result, mask=i_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, index_dim, power):
        super().__init__()
        self.power = power

    def forward(self, x, indices):
        out = torch.empty_like(indices, dtype=x.dtype)
        batch_size = x.shape[0]
        grid = (batch_size,)
        _pow_gather_kernel[grid](
            x, indices, out,
            x.shape[1], indices.shape[1],
            power=self.power,
            BLOCK_I=32,
        )
        return out
