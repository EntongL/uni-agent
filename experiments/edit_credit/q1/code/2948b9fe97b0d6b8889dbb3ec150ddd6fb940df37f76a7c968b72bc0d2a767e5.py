import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_gelu_tril_kernel(
    X, W, B, Y,
    M, N, K,
    sxm, sxk,
    swo, swk,
    sym, syn,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = X + offs_m[:, None] * sxm + offs_k[None, :] * sxk
    w_ptrs = W + offs_n[None, :] * swo + offs_k[:, None] * swk

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        kk = _k * BLOCK_K + offs_k
        k_valid = kk < K
        x_mask = mask_m[:, None] & k_valid[None, :]
        w_mask = k_valid[:, None] & mask_n[None, :]
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(x_tile, w_tile)
        x_ptrs += BLOCK_K * sxk
        w_ptrs += BLOCK_K * swk

    if HAS_BIAS:
        b_tile = tl.load(B + offs_n, mask=mask_n, other=0.0)
        acc += b_tile[None, :]

    sqrt2 = 1.4142135623730951
    u = acc / sqrt2
    erf_val = tl.math.erf(u)
    gelu_val = 0.5 * acc * (1.0 + erf_val)

    tril_keep = (offs_n[None, :] <= offs_m[:, None])
    out = tl.where(tril_keep, gelu_val, 0.0)

    y_ptrs = Y + offs_m[:, None] * sym + offs_n[None, :] * syn
    y_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(y_ptrs, out, mask=y_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.has_bias = bool(bias)
        # Own an nn.Linear so parameter names/shapes (linear.weight, linear.bias)
        # match the reference Model exactly for state_dict transfer.
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        W = self.linear.weight            # (N, K)
        b = self.linear.bias              # (N,) or None

        y = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

        has_bias = b is not None
        bptr = b if has_bias else W  # dummy pointer when no bias

        _linear_gelu_tril_kernel[grid](
            x, W, bptr, y,
            M, N, K,
            x.stride(0), x.stride(1),
            W.stride(0), W.stride(1),
            y.stride(0), y.stride(1),
            HAS_BIAS=has_bias,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return y
