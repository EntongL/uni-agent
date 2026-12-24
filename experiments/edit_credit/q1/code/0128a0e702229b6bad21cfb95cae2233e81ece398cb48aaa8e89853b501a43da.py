import torch
import torch.nn as nn
import triton
import triton.language as tl

_PROBE = 3  # P1: plain mul | P2: +no-store launch | P3: +full gather-mul launch


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr, C):
    b = tl.program_id(0)
    j = tl.program_id(1)
    col = tl.load(idx_ptr + b * C + j)
    xval = tl.load(x_ptr + b * C + col)
    pval = tl.load(p_ptr + j)
    tl.store(out_ptr + b * C + j, xval * pval)


@triton.jit
def _probe_launch_kernel(p_ptr):
    s = tl.load(p_ptr)
    s = s + 1


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        with torch.no_grad():
            self.param_dict = nn.ParameterDict(
                {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
            )
        self.input_size = input_size

    def forward(self, x, indices):
        p = self.param_dict["param_0"]
        if _PROBE == 1:
            return x * p
        out = x * p
        _probe_launch_kernel[(1,)](p)
        if _PROBE == 2:
            return out
        C = x.shape[1]
        B = x.shape[0]
        o2 = torch.empty_like(x)
        _gather_mul_kernel[(B, C)](x, indices, p, o2, C)
        return o2
