import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, p_ptr, out_ptr,
                       M, N,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = m < M
    mask_n = n < N
    mask = mask_m[:, None] & mask_n[None, :]

    idx = tl.load(idx_ptr + m, mask=mask_m, other=0)  # [BLOCK_M]
    # gather: out[m, n] = x[m, idx[m]] * p[n]
    xv = tl.load(x_ptr + m[:, None] * N + idx[:, None], mask=mask, other=0.0)
    pv = tl.load(p_ptr + n, mask=mask_n, other=0.0)  # [BLOCK_N]
    out = xv * pv[None, :]
    tl.store(out_ptr + m[:, None] * N + n[None, :], out, mask=mask)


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
        BLOCK_M = 16
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gather_mul_kernel[grid](x, indices, param_to_use, out, M, N,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
