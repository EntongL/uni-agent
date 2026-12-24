import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, param_ptr, out_ptr,
                        input_size,
                        BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < input_size

    # gather x[row, idx[row]] -> scalar
    idx = tl.load(idx_ptr + row)
    xv = tl.load(x_ptr + row * input_size + idx)

    p = tl.load(param_ptr + cols, mask=col_mask, other=0.0)
    res = xv * p
    tl.store(out_ptr + row * input_size + cols, res, mask=col_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        param = self.param_dict["param_0"].reshape(-1).contiguous()

        batch_size = x.shape[0]
        input_size = self.input_size

        out = torch.empty_like(x)

        BLOCK_N = triton.next_power_of_2(input_size)
        _gather_mul_kernel[(batch_size,)](
            x, indices, param, out,
            input_size,
            BLOCK_N=BLOCK_N,
        )
        return out
