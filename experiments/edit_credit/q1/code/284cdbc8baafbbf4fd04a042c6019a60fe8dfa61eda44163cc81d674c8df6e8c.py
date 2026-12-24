import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(
    X, Out,
    N, M, D,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_n = pid_n * 16 + tl.arange(0, 16)
    offs_m = pid_m * 16 + tl.arange(0, 16)

    nmask = offs_n < N
    mmask = offs_m < M

    prod = tl.full((16, 16), 1.0, dtype=tl.float32)
    for k in tl.range(0, D):
        ptrs = X + (offs_n[:, None] * M + offs_m[None, :]) * D + k
        vals = tl.load(ptrs, mask=nmask[:, None] & mmask[None, :], other=1.0)
        prod = prod * vals.to(tl.float32)

    lm = offs_n[:, None] >= offs_m[None, :]
    mask = lm & nmask[:, None] & mmask[None, :]
    z = tl.full((16, 16), 0.0, dtype=X.dtype.element_ty)
    out = tl.where(mask, prod, z).to(X.dtype.element_ty)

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
        grid = (triton.cdiv(N, 16), triton.cdiv(M, 16))
        _prod_tril_kernel[grid](
            x3, out, N, M, D,
        )
        return out
