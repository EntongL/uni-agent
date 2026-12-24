import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(
    X, Out,
    N, M, D,
    BLK_N, BLK_M,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * BLK_N + tl.arange(0, BLK_N)
    offs_m = pid_m * BLK_M + tl.arange(0, BLK_M)

    nmask = offs_n < N
    mmask = offs_m < M

    prod = tl.zeros((BLK_N, BLK_M), dtype=X.dtype.element_ty)
    for k in tl.range(0, D):
        ptrs = X + (offs_n[:, None] * M + offs_m[None, :]) * D + k
        vals = tl.load(ptrs, mask=nmask[:, None] & mmask[None, :], other=1.0)
        prod = prod * vals

    lm = offs_n[:, None] >= offs_m[None, :]
    out = tl.where(lm & nmask[:, None] & mmask[None, :], prod, 0.0)

    out_ptrs = Out + offs_n[:, None] * M + offs_m[None, :]
    tl.store(out_ptrs, out, mask=nmask[:, None] & mmask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x3 = x.contiguous()
        N, M, D = x3.shape
        out = torch.empty((N, M), dtype=x3.dtype, device=x3.device)
        BLK_N = 32
        BLK_M = 32
        grid = (triton.cdiv(N, BLK_N), triton.cdiv(M, BLK_M))
        _prod_tril_kernel[grid](
            x3, out, N, M, D, BLK_N, BLK_M,
        )
        return out
