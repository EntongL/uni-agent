import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(X, Idx, Param, Out,
                       x_stride0, x_stride1,
                       idx_stride0, idx_stride1,
                       out_stride0, out_stride1,
                       N, K,
                       BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    n_mask = offs_n < N
    k_mask = offs_k < K
    mask = n_mask[:, None] & k_mask[None, :]

    col = tl.load(Idx + offs_n * idx_stride0 + offs_k * idx_stride1,
                  mask=n_mask[:, None] & k_mask[None, :], other=0)
    xval = tl.load(X + offs_n[:, None] * x_stride0 + col * x_stride1, mask=mask, other=0.0)
    pval = tl.load(Param + offs_k[None, :] * 1, mask=k_mask[None, :], other=0.0)

    res = xval * pval
    tl.store(Out + offs_n[:, None] * out_stride0 + offs_k[None, :] * out_stride1, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        N, K = x.shape
        out = torch.empty_like(x)
        param_to_use = self.param_dict["param_0"]

        BLOCK_N = 32
        BLOCK_K = 32
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(K, BLOCK_K))
        _gather_mul_kernel[grid](
            x, indices, param_to_use, out,
            x.stride(0), x.stride(1),
            indices.stride(0), indices.stride(1),
            out.stride(0), out.stride(1),
            N, K,
            BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
