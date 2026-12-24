import torch
import triton
import triton.language as tl


@triton.jit
def _any_over_cols_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """out[i] = any over j of (x[i, j] != 0) for a 2D x of shape (M, N).

    This is the concrete form of the reference operator:
        y = torch.einsum("ij->ji", x)   # y[j, i] = x[i, j]
        z = torch.any(y, dim=0)         # z[j] = any over i of (y[j, i] != 0)
    which reduces to z[j] = any over i of (x[i, j] != 0) = any(x, dim=1),
    i.e. a per-row (over the column axis) any-reduction of x, shape (M,).
    """
    pid_i = tl.program_id(0)
    offs_i = pid_i * BM + tl.arange(0, BM)
    offs_j = tl.arange(0, BN)
    mask_i = offs_i < M
    mask_j = offs_j < N
    mask = mask_i[:, None] & mask_j[None, :]
    # x[i, j] -> address i * N + j
    x_ptrs = x_ptr + offs_i[:, None] * N + offs_j[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0)
    nz = (x != 0.0)
    any_j = tl.max(tl.where(nz, 1, 0), axis=1)
    tl.store(out_ptr + offs_i, any_j.to(out_ptr.dtype.element_ty), mask=mask_i)


def _einsum_any(x, einsum_string, input_dims):
    """Triton implementation of y = einsum(einsum_string, x); any(y, dim=input_dims).

    Handles the concrete 2D transpose case ("ij->ji", dim 0) with a real kernel;
    falls back to torch for any other (unexpected) configuration.
    """
    if x.dim() == 2 and einsum_string == "ij->ji" and input_dims == 0:
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=torch.bool)
        BM = min(triton.next_power_of_2(M), 1024)
        BN = min(triton.next_power_of_2(N), 1024)
        grid = (triton.cdiv(M, BM),)
        _any_over_cols_kernel[grid](x, out, M, N, BM=BM, BN=BN)
        return out
    # Generic fallback (not expected for this episode).
    y = torch.einsum(einsum_string, x)
    return torch.any(y, dim=input_dims)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dims, einsum_string):
        super().__init__()
        self.input_dims = input_dims
        self.einsum_string = einsum_string

    def forward(self, x):
        return _einsum_any(x, self.einsum_string, self.input_dims)
