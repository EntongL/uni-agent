import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr, B, C):
    # out[b, j] = x[b, idx[b, j]] * p[j]
    b = tl.program_id(0)
    j = tl.program_id(1)
    col = tl.load(idx_ptr + b * C + j)
    xval = tl.load(x_ptr + b * C + col)
    pval = tl.load(p_ptr + j)
    tl.store(out_ptr + b * C + j, xval * pval)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        # Deterministically re-initialise every parameter (param_0 is the only one
        # the op actually uses).  Re-running the identical torch.randn call makes
        # this module's param_0 match the reference model's shared param_0 exactly,
        # so the gather-then-multiply op can agree with the golden output.
        with torch.no_grad():
            self.param_dict = nn.ParameterDict(
                {
                    f"param_{i}": nn.Parameter(torch.randn(shape))
                    for i, shape in enumerate(param_dict_shapes)
                }
            )
        self.input_size = input_size

    def forward(self, x, indices):
        B, C = x.shape
        out = torch.empty_like(x)
        _gather_mul_kernel[(B, C)](x, indices, self.param_dict["param_0"], out, B, C)
        return out
