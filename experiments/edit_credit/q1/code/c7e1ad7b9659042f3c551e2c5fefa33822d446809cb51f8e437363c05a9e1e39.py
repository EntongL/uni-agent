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

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = offs_m < M
    n_mask = offs_n < N
    mask2d = m_mask[:, None] & n_mask[None, :]

    # gather: indices[b, 0] in [0, N)
    idx = tl.load(idx_ptr + offs_m, mask=m_mask, other=0)

    # x[b, idx[b]] -> [BLOCK_M, 1]
    x_gather = tl.load(x_ptr + offs_m[:, None] * N + idx[:, None], mask=m_mask[:, None], other=0.0)

    # param[0, n] -> [1, BLOCK_N]
    p = tl.load(p_ptr + offs_n, mask=n_mask, other=0.0)

    # result[b, n] = x[b, idx[b]] * p[0, n]
    res = x_gather * p[None, :]

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], res, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        x = x.contiguous()
        param_to_use = self.param_dict["param_0"].contiguous()
        M, N = x.shape
        out = torch.empty_like(x)

        BLOCK_M = 64
        BLOCK_N = 64
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _gather_mul_kernel[grid](x, indices, param_to_use, out, M, N,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
