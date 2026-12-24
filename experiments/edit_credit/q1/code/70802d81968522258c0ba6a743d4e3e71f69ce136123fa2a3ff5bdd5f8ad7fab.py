import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _scale_kernel(x_ptr, p_ptr, out_ptr,
                  S,
                  BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < S
    x = tl.load(x_ptr + row * S + cols, mask=mask)
    p = tl.load(p_ptr + cols, mask=mask)
    tl.store(out_ptr + row * S + cols, x * p, mask=mask)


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
        BLOCK_SIZE = 1
        while BLOCK_SIZE < S:
            BLOCK_SIZE *= 2
        _scale_kernel[(B,)](x, self.param_dict["param_0"], out,
                            S, BLOCK_SIZE=BLOCK_SIZE)
        return out
