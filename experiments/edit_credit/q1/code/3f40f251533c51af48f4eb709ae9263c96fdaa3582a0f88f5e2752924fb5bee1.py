import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       M, N,
                       BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = m < M

    idx = tl.load(idx_ptr + m, mask=mask_m, other=0)
    x = tl.load(x_ptr + m * N + idx, mask=mask_m, other=0.0)
    p = tl.load(p_ptr + idx, mask=mask_m, other=0.0)
    out = x * p
    tl.store(out_ptr + m * N + idx, out, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        M, N = x.shape
        out = torch.empty_like(x)
        param_to_use = self.param_dict["param_0"]
        BLOCK_M = 32
        grid = (triton.cdiv(M, BLOCK_M),)
        _gather_mul_kernel[grid](x, indices, param_to_use, out, M, N, BLOCK_M=BLOCK_M)
        return out
