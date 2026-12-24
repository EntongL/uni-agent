import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr, C):
    # out[b, j] = x[b, idx[b, j]] * p[j];  x/idx/out are C-contiguous row-major (b, C)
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
        # the op actually uses).  Re-running the identical torch.randn call keeps
        # this module's param_0 aligned with the reference model's shared param_0.
        with torch.no_grad():
            self.param_dict = nn.ParameterDict(
                {
                    f"param_{i}": nn.Parameter(torch.randn(shape))
                    for i, shape in enumerate(param_dict_shapes)
                }
            )
        self.input_size = input_size

    def forward(self, x, indices):
        # x arrives from the CPU generator (possibly non-contiguous) -- force the
        # C-contiguous (b, C) layout the kernel indexes as b * C + col; no-op if
        # already contiguous.
        x = x.contiguous()
        indices = indices.contiguous()
        if x.dim() != 2:
            raise ValueError(f"expected 2D x, got shape {tuple(x.shape)}")
        C = x.shape[1]
        B = x.shape[0]
        out = torch.empty_like(x)
        _gather_mul_kernel[(B, C)](x, indices, self.param_dict["param_0"], out, C)
        return out
