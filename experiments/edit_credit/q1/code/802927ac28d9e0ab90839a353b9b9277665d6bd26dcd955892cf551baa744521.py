import torch
import triton
import triton.language as tl


# Single fused kernel, one program handles the whole bmm + count_nonzero.
# C[b, m, k] = sum_n x[b, m, n] * y[b, n, k]; count nonzero over the chosen dim.
@triton.jit
def _bmm_count_nonzero_fused(
    x_ptr, y_ptr, out_ptr,
    B, M, N, K,
    dim,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    k_off = tl.arange(0, BK)
    k_mask = k_off < K

    out_b = tl.zeros((1,), dtype=tl.int64)
    out_0 = tl.zeros((1,), dtype=tl.int64)

    for b in range(B):
        x_b = x_ptr + b * M * N
        y_b = y_ptr + b * N * K
        for m in range(M):
            acc = tl.zeros((BK,), dtype=x_ptr.dtype.element_ty)
            for n_start in tl.range(0, N, BN):
                n_off = n_start + tl.arange(0, BN)
                n_mask = n_off < N
                xv = tl.load(x_b + (m * N + n_off), mask=n_mask, other=0.0)  # (BN,)
                y_ptrs = y_b + n_off[:, None] * K + k_off[None, :]
                yv = tl.load(y_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                acc += tl.sum(xv[:, None] * yv, 0)  # (BK,)
            nz = tl.sum(((acc != 0) & k_mask).to(tl.int32), 0)
            nz64 = nz.to(tl.int64)
            if dim == 2:
                tl.store(out_ptr + b * M + m, nz64)
            elif dim == 1:
                out_b = out_b + nz64
            else:
                out_0 = out_0 + nz64
        if dim == 1:
            tl.store(out_ptr + b, tl.sum(out_b, 0))

    if dim == 0:
        tl.store(out_ptr, tl.sum(out_0, 0))


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, N = x.shape
        K = y.shape[2]
        dev = x.device

        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        dim = self.dim
        if dim == 2:
            out = torch.empty((B, M), device=dev, dtype=torch.int64)
        elif dim == 1:
            out = torch.empty((B,), device=dev, dtype=torch.int64)
        else:
            out = torch.empty((1,), device=dev, dtype=torch.int64)

        _bmm_count_nonzero_fused[(1,)](x, y, out, B, M, N, K, dim, BN=BN, BK=BK)
        return out
