import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       K: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, K)
    x_row = x_ptr + row * K
    idx_val = tl.load(idx_ptr + row)
    gathered = tl.load(x_row + idx_val)
    p_val = tl.load(p_ptr + cols)
    result = gathered * p_val
    tl.store(out_ptr + row * K + cols, result)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        K = self.input_size
        out = torch.empty_like(x)
        B = x.shape[0]
        _gather_mul_kernel[(B,)](
            x, indices, self.param_dict["param_0"], out, K=K
        )
        return out
