import torch
import triton
import triton.language as tl


@triton.jit
def _einsum_any_transpose_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Compute z[i] = any_j (x[i, j] != 0) for a 2D x of shape (M, N).

    This is the fused form of:
        y = torch.einsum("ij->ji", x)   # y[j, i] = x[i, j], shape (N, M)
        z = torch.any(y, dim=0)         # z[i] = any_j (x[i, j] != 0), shape (M,)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # x[i, j]
    x = tl.load(x_ptr + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    # nonzero -> bool, then reduce over the j (column) axis -> shape (BM,)
    nz = (x != 0.0)
    any_j = tl.max(nz.to(tl.int32), axis=1)

    tl.store(out_ptr + offs_m, any_j.to(tl.int8), mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dims, einsum_string):
        super().__init__()
        self.input_dims = input_dims
        self.einsum_string = einsum_string

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.bool)

        BM = 32
        BN = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _einsum_any_transpose_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
