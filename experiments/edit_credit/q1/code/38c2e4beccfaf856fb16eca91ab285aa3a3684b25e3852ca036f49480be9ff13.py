import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       S, B,
                       BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < S

    x = tl.load(x_ptr + row * S + cols, mask=mask)
    idx = tl.load(idx_ptr + row * 1)
    idx = tl.broadcast_to(idx, (BLOCK_SIZE,))
    p = tl.load(p_ptr + idx, mask=mask)
    r = x * p
    tl.store(out_ptr + row * S + cols, r, mask=mask)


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
        _gather_mul_kernel[(B,)](x, indices, self.param_dict["param_0"], out,
                                 S, B, BLOCK_SIZE=BLOCK_SIZE)
        return out
