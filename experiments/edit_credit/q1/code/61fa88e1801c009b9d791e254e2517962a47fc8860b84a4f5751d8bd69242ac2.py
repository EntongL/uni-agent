import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_row(x_ptr, idx_ptr, p_ptr, out_ptr,
                    S,
                    BLOCK_SIZE: tl.constexpr):
    # One program per row.  Reads the contiguous row x[b, :], the single
    # per-row gather index idx[b, 0], the contiguous first-parameter vector,
    # multiplies and writes the contiguous result row.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < S
    idx = tl.load(idx_ptr + row)
    xv = tl.load(x_ptr + row * S + cols, mask=mask)
    pv = tl.load(p_ptr + idx, mask=mask)
    tl.store(out_ptr + row * S + cols, xv * pv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        B, S = x.shape
        out = torch.empty_like(x)
        idx_flat = indices.reshape(-1)
        _gather_mul_row[(B,)](x, idx_flat, self.param_dict["param_0"], out,
                              S, BLOCK_SIZE=triton.next_power_of_2(S))
        return out
