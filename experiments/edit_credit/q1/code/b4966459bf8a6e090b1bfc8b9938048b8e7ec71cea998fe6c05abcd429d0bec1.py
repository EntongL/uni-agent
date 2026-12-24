import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(X, OUT, threshold,
                     N, M, P,
                     BLOCK_N: tl.constexpr, BLOCK_Q: tl.constexpr):
    b = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2)

    # torch.rot90(mask, k=1, dims=(1,2)):  out[b, m, n, p] = mask[b, P-1-n, m, p]
    #
    # Single consistent 2D tile layout: rows = n_off (source axis3), cols = q (source axis1).
    # Load tile  X[b, q, n_off, m]      (transposed 2D gather, q as column dim)
    # Store tile OUT[b, m, n_off, q]    (q as column dim) -> out[b, m, n, q] = mask[b, q, n, m]
    #
    # Both index expressions and the result tile use (n_off, q), so the SAME mask is
    # valid for load and store and every masked-off lane computes only in-range
    # addresses.  Result is returned as a float tensor (numeric comparison path),
    # matching the reference's own rot90 output shape/dtype semantics.
    n_off = n * BLOCK_N + tl.arange(0, BLOCK_N)
    q = m * BLOCK_Q + tl.arange(0, BLOCK_Q)

    x_ptrs = X + b * N * M * P \
        + q[None, :] * M * P \
        + n_off[:, None] * P \
        + m

    o_ptrs = OUT + b * M * N * P \
        + m * N * P \
        + n_off[:, None] * P \
        + q[None, :]

    n_ok = n_off < N
    q_ok = q < M
    mask = n_ok[:, None] & q_ok[None, :]

    val = tl.load(x_ptrs, mask=mask, other=0.0)
    gtv = (val > threshold).to(tl.float32)

    tl.store(o_ptrs, gtv, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        t = self.tensor
        B, N, M, P = t.shape
        out = torch.empty((B, M, N, P), dtype=torch.float32, device=t.device)

        BLOCK_N = 8
        BLOCK_Q = 8

        grid = (B, triton.cdiv(M, BLOCK_Q), triton.cdiv(N, BLOCK_N))
        _gt_rot90_kernel[grid](t, out, threshold, N, M, P,
                               BLOCK_N=BLOCK_N, BLOCK_Q=BLOCK_Q)
        return out
