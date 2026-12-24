import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_leakyrelu_kernel(X, OUT, xnumel,
                            BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < xnumel
    x = tl.load(X + offsets, mask=mask)
    # expm1
    e = tl.exp(x) - 1.0
    # leaky relu with negative_slope passed as a scalar via parameter
    # We'll handle negative_slope outside or pass it
    OUT_PTR = OUT
    tl.store(OUT_PTR + offsets, e, mask=mask)


@triton.jit
def _fused_kernel(X, W, LB, MB, OUT,
                  M, N, K,
                  negative_slope,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # X: (M, K) preprocessed (expm1 applied)
    # W: (N, K) linear weight
    # LB: (N,) linear bias
    # MB: (N,) model bias
    # OUT: (M, N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BM, BN), dtype=X.dtype.element_ty)
    for k_start in range(0, K, BK):
        rk_mask = (k_start + rk) < K
        # Load X tile: (BM, BK)
        x_ptrs = X + rm[:, None] * K + (k_start + rk)[None, :]
        x_mask = mask_m[:, None] & rk_mask[None, :]
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
        # Apply expm1 + leaky relu
        x_tile = tl.exp(x_tile) - 1.0
        x_tile = tl.where(x_tile > 0, x_tile, x_tile * negative_slope)
        # Load W tile: (BN, BK)
        w_ptrs = W + rn[:, None] * K + (k_start + rk)[None, :]
        w_mask = mask_n[:, None] & rk_mask[None, :]
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)
        # Dot: (BM, BK) @ (BK, BN) -> need W transposed
        # w_tile is (BN, BK), we need (BK, BN)
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # Add biases
    lb = tl.load(LB + rn, mask=mask_n, other=0.0)
    mb = tl.load(MB + rn, mask=mask_n, other=0.0)
    acc += (lb + mb)[None, :]

    # Store
    out_ptrs = OUT + rm[:, None] * N + rn[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, bias_shape):
        super().__init__()
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._negative_slope = negative_slope
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        M, K = x.shape
        N = self._out_features
        negative_slope = self._negative_slope

        x_contig = x.contiguous()
        W = self.linear.weight.contiguous()  # (N, K)
        LB = self.linear.bias.contiguous() if self.linear.bias is not None else torch.zeros(N, device=x.device, dtype=x.dtype)
        MB = self.bias.contiguous()

        OUT = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Choose block sizes
        BM = min(triton.next_power_of_2(M), 16)
        BN = min(triton.next_power_of_2(N), 16)
        BK = min(triton.next_power_of_2(K), 32)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_kernel[grid](x_contig, W, LB, MB, OUT,
                            M, N, K,
                            negative_slope,
                            BM=BM, BN=BN, BK=BK)
        return OUT
