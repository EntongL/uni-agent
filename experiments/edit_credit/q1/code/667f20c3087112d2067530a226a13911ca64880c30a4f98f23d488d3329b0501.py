import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_mul_kernel(
    X_ptr,   # fp32 (M, N)
    IDX_ptr, # int64 (M, K)
    P_ptr,   # fp32 (N,)
    OUT_ptr, # fp32 (M, K)
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mask_m = rm < M
    mask_k = rk < K
    mask = mask_m[:, None] & mask_k[None, :]

    # idx[m, k] = gather offset along dim 1 of x (clean int64 load)
    idx = tl.load(IDX_ptr + rm[:, None] * K + rk[None, :], mask=mask, other=0)

    # gather along dim 1: x[m, idx[m, k]] and the matching param_0[idx[m, k]]
    xv = tl.load(X_ptr + rm[:, None] * N + idx, mask=mask)
    pv = tl.load(P_ptr + idx, mask=mask)

    val = xv * pv
    tl.store(OUT_ptr + rm[:, None] * K + rk[None, :], val, mask=mask)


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
        K = indices.shape[1]
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)

        BM = 64
        BK = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(K, BK))
        _gather_mul_kernel[grid](x, indices, param0, out, M, N, K, BLOCK_M=BM, BLOCK_K=BK)

        return out
