import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(x_ptr, idx_ptr, param_ptr, out_ptr,
                       M, N,
                       BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # one gathered column per row: idx[m] in [0, N)
    idx = tl.load(idx_ptr + offs_m, mask=mask_m, other=0)          # (BM,)
    gv = tl.load(x_ptr + offs_m * N + idx)                          # (BM,) scalar gather
    pvals = tl.load(param_ptr + offs_n)                             # (BN,) param_0 row

    # gather_result[m, n] = x[m, idx[m]] (col per row); param_0[m, n] = param_0[n]
    res = gv[:, None] * pvals[None, :]                              # (BM, BN)

    # masks: rank-1 bool broadcast (no [:,None]); tl.where keeps (BM,BN)
    res = tl.where(mask_m[:, None], res, 0.0)
    res = tl.where(mask_n[None, :], res, 0.0)

    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, input_size, param_dict_shapes):
        super().__init__()
        self.param_dict = nn.ParameterDict(
            {f"param_{i}": nn.Parameter(torch.randn(shape)) for i, shape in enumerate(param_dict_shapes)}
        )
        self.input_size = input_size

    def forward(self, x, indices):
        M, N = x.shape[0], x.shape[1]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        param = self.param_dict["param_0"]
        BM = 32
        BN = 128
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _gather_mul_kernel[grid](x, indices, param, out, M, N, BM=BM, BN=BN)
        return out
