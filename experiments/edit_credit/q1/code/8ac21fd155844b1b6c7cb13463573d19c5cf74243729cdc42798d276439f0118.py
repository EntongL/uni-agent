import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    x_ptr,
    indices_ptr,
    param_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # gather column index for each row
    idx = tl.load(indices_ptr + offs_m, mask=mask_m, other=0)  # (BLOCK_M,)

    # gather x[m, idx[m]] -> (BLOCK_M,)
    xg = tl.load(x_ptr + offs_m * N + idx, mask=mask_m, other=0.0)  # (BLOCK_M,)

    # param vector (BLOCK_N,) broadcast to (BLOCK_M, BLOCK_N)
    p = tl.load(param_ptr + offs_n, mask=mask_n, other=0.0)  # (BLOCK_N,)

    res = xg[:, None] * p[None, :]  # (BLOCK_M, BLOCK_N)

    out_ptr = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, res, mask=mask_m[:, None] & mask_n[None, :])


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
        param0 = self.param_dict["param_0"].contiguous()

        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 32
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gather_mul_kernel[grid](x, indices, param0, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
