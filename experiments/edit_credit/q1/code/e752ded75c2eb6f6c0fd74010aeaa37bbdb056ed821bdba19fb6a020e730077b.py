import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator semantics (do NOT assume elementwise mat-scalar mult):
#   y   = sigmoid(x)                      (elementwise, whole tensor)
#   out = nn.GLU(dim=-1)(y)
# GLU(dim=-1) splits the LAST dim into two contiguous halves of width K
# (input last dim = 2K) and computes  out = y[..., :K] * sigmoid(y[..., K:]).
# Therefore, for x of shape (..., 2K) with row-major contiguous layout:
#   out[..., k] = sigmoid(x[..., k]) * sigmoid(sigmoid(x[..., k + K]))
# Final out shape is (..., K).


@triton.jit
def _sigmoid_glu_kernel(
    X,            # pointer to contiguous input of logical shape (M, 2K)
    OUT,          # pointer to output buffer of logical shape (M, K)
    M,            # number of rows (flattened leading dims)
    ROW2K,        # input row stride in elements == 2*K
    K,            # half width of last dim
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_k = offs_k < K
    mask = mask_m[:, None] & mask_k[None, :]

    row_base = offs_m[:, None] * ROW2K
    # first half element y[..., k]   == sigmoid(x[..., k])
    # second half element y[...,k+K] == sigmoid(x[..., k+K])
    x_first = tl.load(X + row_base + offs_k[None, :], mask=mask, other=0.0)
    x_second = tl.load(X + row_base + (K + offs_k)[None, :], mask=mask, other=0.0)

    y_first = tl.sigmoid(x_first)
    y_second = tl.sigmoid(x_second)

    res = y_first * tl.sigmoid(y_second)

    out_off = offs_m[:, None] * K + offs_k[None, :]
    tl.store(OUT + out_off, res, mask=mask)


def _next_pow2_at_least(v: int) -> int:
    n = max(1, int(v))
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.contiguous()
        full_shape = xf.shape
        last = int(full_shape[-1])
        K = last // 2

        # flatten all leading dims into a single row axis
        lead = 1
        for d in full_shape[:-1]:
            lead *= int(d)
        M = int(lead)

        ROW2K = last          # input is contiguous over its last dim of width 2K
        # note: full tensor is row-major contiguous, so row stride == last == 2K

        out_flat = torch.empty((M, K), device=xf.device, dtype=xf.dtype)

        BLOCK_M = min(_next_pow2_at_least(M), 64)
        BLOCK_K = min(_next_pow2_at_least(K), 64)
        BLOCK_M = max(1, min(BLOCK_M, 64))
        BLOCK_K = max(1, min(BLOCK_K, 64))

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _sigmoid_glu_kernel[grid](
            xf, out_flat, M, ROW2K, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )

        out_shape = tuple(int(d) for d in full_shape[:-1]) + (K,)
        return out_flat.reshape(out_shape)
