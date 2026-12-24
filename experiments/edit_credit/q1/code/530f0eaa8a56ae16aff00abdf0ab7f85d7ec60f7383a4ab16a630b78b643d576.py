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
    x_stride_m,
    x_stride_n,
    idx_stride_m,
    out_stride_m,
    out_stride_n,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    idx = tl.load(IDX + offs_m * idx_stride_m, mask=mask_m, other=0)
    # gather along dim 1: OUT[m, n] = X[m, idx[m]]
    val = tl.load(X + offs_m[:, None] * x_stride_m + idx[:, None] * x_stride_n, mask=mask2d, other=0.0)
    tl.store(OUT + offs_m[:, None] * out_stride_m + offs_n[None, :] * out_stride_n, val, mask=mask2d)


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
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gather2d_kernel[grid](
            x, indices, out,
            M, N,
            x.stride(0), x.stride(1),
            indices.stride(0),
            out.stride(0), out.stride(1),
            BM=BM, BN=BN,
        )
        # replicate the reference's implicit-broadcast elementwise multiply
        result = out * param
        return result
