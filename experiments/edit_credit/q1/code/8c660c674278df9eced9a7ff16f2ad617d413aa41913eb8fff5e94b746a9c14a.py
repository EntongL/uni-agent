import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, param_ptr, out_ptr,
                       M, N,
                       BLOCK_M: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # indices: (M,1) -> gather one column per row
    idx = tl.load(idx_ptr + offs_m, mask=mask_m, other=0)  # (BLOCK_M,)

    # gather x[m, idx[m]] -> (BLOCK_M,)
    vals = tl.load(x_ptr + offs_m * N + idx, mask=mask_m, other=0.0)

    # param is (1, N); the gathered column is idx, so param value = param[idx]
    pvals = tl.load(param_ptr + idx, mask=mask_m, other=0.0)

    res = vals * pvals
    tl.store(out_ptr + offs_m, res, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        param = self.param_dict["param_0"]
        BLOCK_M = 16
        grid = (triton.cdiv(M, BLOCK_M),)
        _gather_mul_kernel[grid](x, indices, param, out, M, N, BLOCK_M=BLOCK_M)
        return out
