import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather2d_kernel(
    X,
    IDX,
    OUT,
    M,
    N,
    K,
    x_stride_m,
    x_stride_n,
    idx_stride_m,
    idx_stride_k,
    out_stride_m,
    out_stride_n,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)
    mask_m = offs_m < M
    mask_k = offs_k < K
    mask2d = mask_m[:, None] & mask_k[None, :]

    # indices is [M, K]; each (m,k) gathers column idx[m,k] of x[m,:]
    idx = tl.load(IDX + offs_m[:, None] * idx_stride_m + offs_k[None, :] * idx_stride_k,
                  mask=mask2d, other=0)
    val = tl.load(X + offs_m[:, None] * x_stride_m + idx * x_stride_n, mask=mask2d, other=0.0)
    tl.store(OUT + offs_m[:, None] * out_stride_m + offs_k[None, :] * out_stride_n, val, mask=mask2d)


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
        param = self.param_dict["param_0"].contiguous()

        M, N = x.shape
        K = indices.shape[1]
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)

        BM = 16
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(K, BK))
        _gather2d_kernel[grid](
            x, indices, out,
            M, N, K,
            x.stride(0), x.stride(1),
            indices.stride(0), indices.stride(1),
            out.stride(0), out.stride(1),
            BM=BM, BK=BK,
        )
        # replicate the reference's implicit-broadcast elementwise multiply: [M,K] * [1,N] -> [M,N]
        result = out * param
        return result
