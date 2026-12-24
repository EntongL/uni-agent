import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_gemm1_kernel(
    x_ptr, w1_ptr, b1_ptr, h_ptr,
    M, K1, N1,
    BM: tl.constexpr, BN: tl.constexpr,
):
    """Compute h = softplus(x @ W1^T + b1). x:(M,K1), W1:(N1,K1), h:(M,N1)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    # K1 is small (3), load all K1 elements manually
    # x_tile: (BM, K1) but K1 may not be power of 2, so we loop
    # Actually let's just do elementwise multiply-sum since K1 is tiny
    # h[m, n] = sum_{k=0}^{K1-1} x[m,k] * W1[n,k] + b1[n]

    # Load bias for this tile
    b1_vals = tl.load(b1_ptr + rn)  # (BN,)

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, K1):
        x_vals = tl.load(x_ptr + rm * K1 + k)  # (BM,)
        w1_vals = tl.load(w1_ptr + rn * K1 + k)  # (BN,)
        acc += x_vals[:, None] * w1_vals[None, :]

    acc += b1_vals[None, :]

    # softplus: log(1 + exp(x))
    acc = tl.log(1.0 + tl.exp(acc))

    h_ptrs = h_ptr + rm[:, None] * N1 + rn[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N1)
    tl.store(h_ptrs, acc, mask=mask)


@triton.jit
def _gemm2_bias_kernel(
    h_ptr, w2_ptr, b2_ptr, out_ptr,
    M, K2, N2,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Compute out = h @ W2^T + b2. h:(M,K2), W2:(N2,K2), out:(M,N2)"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=h_ptr.dtype.element_ty)
    for k in tl.range(0, K2, BK):
        h_ptrs = h_ptr + rm[:, None] * K2 + (k + rk)[None, :]
        h_mask = (rm[:, None] < M) & ((k + rk)[None, :] < K2)
        h_tile = tl.load(h_ptrs, mask=h_mask, other=0.0)

        w2_ptrs = w2_ptr + rn[:, None] * K2 + (k + rk)[None, :]
        w2_mask = (rn[:, None] < N2) & ((k + rk)[None, :] < K2)
        w2_tile = tl.load(w2_ptrs, mask=w2_mask, other=0.0)

        acc += tl.dot(h_tile, tl.trans(w2_tile))

    b2_vals = tl.load(b2_ptr + rn, mask=rn < N2, other=0.0)
    acc += b2_vals[None, :]

    out_ptrs = out_ptr + rm[:, None] * N2 + rn[None, :]
    out_mask = (rm[:, None] < M) & (rn[None, :] < N2)
    tl.store(out_ptrs, acc, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        M = x.shape[0]
        K1 = self.input_size
        N1 = self.hidden_size
        N2 = self.output_size
        K2 = self.hidden_size

        dev = x.device
        h = torch.empty((M, N1), device=dev, dtype=x.dtype)
        out = torch.empty((M, N2), device=dev, dtype=x.dtype)

        # Kernel 1: softplus GEMM1
        BM1 = 16
        BN1 = 64  # N1=64, power of 2
        grid1 = (triton.cdiv(M, BM1), triton.cdiv(N1, BN1))
        _softplus_gemm1_kernel[grid1](
            x, self.linear1.weight, self.linear1.bias, h,
            M, K1, N1,
            BM=BM1, BN=BN1,
        )

        # Kernel 2: GEMM2 + bias
        BM2 = 16
        BN2 = 16  # next_power_of_2(10) = 16
        BK2 = 16
        grid2 = (triton.cdiv(M, BM2), triton.cdiv(N2, BN2))
        _gemm2_bias_kernel[grid2](
            h, self.linear2.weight, self.linear2.bias, out,
            M, K2, N2,
            BM=BM2, BN=BN2, BK=BK2,
        )

        return out
