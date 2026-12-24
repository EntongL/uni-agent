import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator semantics (do NOT assume elementwise mat-scalar mult):
#   y   = sigmoid(x)                       (elementwise, whole tensor)
#   out = nn.GLU(dim=-1)(y)
# GLU(dim=-1) splits the LAST dim into two contiguous halves of width K
# (input last dim = 2K) and computes  out = y[..., :K] * sigmoid(y[..., K:]).
# Therefore, for row-major contiguous x of shape (..., 2K):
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
    # y[..., k]   == sigmoid(x[..., k])
    # y[..., k+K] == sigmoid(x[..., k+K])
    x_first = tl.load(X + row_base + offs_k[None, :], mask=mask, other=0.0)
    x_second = tl.load(X + row_base + (K + offs_k)[None, :], mask=mask, other=0.0)

    y_first = tl.sigmoid(x_first)
    y_second = tl.sigmoid(x_second)

    res = y_first * tl.sigmoid(y_second)

    out_off = offs_m[:, None] * K + offs_k[None, :]
    tl.store(OUT + out_off, res, mask=mask)


# Fixed power-of-two tile shapes (safe tl.arange extents); masking keeps the
# kernel correct for arbitrary M and K.  Chosen to match the target op size.
_BLOCK_M = 64
_BLOCK_K = 64


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.contiguous()
        shp = xf.shape                       # torch.Size (tuple subclass)
        last = int(shp[-1])                  # == 2K
        K = last // 2
        M = int(xf.numel()) // last          # product of all leading dims

        out_flat = torch.empty((M, K), device=xf.device, dtype=xf.dtype)

        grid = (triton.cdiv(M, _BLOCK_M), triton.cdiv(K, _BLOCK_K))
        _sigmoid_glu_kernel[grid](
            xf, out_flat, M, last, K,
            BLOCK_M=_BLOCK_M, BLOCK_K=_BLOCK_K,
        )

        # slice + concat on torch.Size yields the target out shape, no loop.
        out_shape = tuple(shp[:-1]) + (K,)
        return out_flat.reshape(out_shape)
