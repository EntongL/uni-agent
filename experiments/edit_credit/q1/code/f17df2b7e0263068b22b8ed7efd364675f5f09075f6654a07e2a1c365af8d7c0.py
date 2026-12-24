import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, c_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    mmask = rm < M
    nmask = rn < N

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)

    for k_start in range(0, K, BK):
        rk_offset = k_start + rk
        kmask = rk_offset < K

        x_ptrs = x_ptr + rm[:, None] * K + rk_offset[None, :]
        w_ptrs = w_ptr + rn[None, :] * K + rk_offset[:, None]

        x_mask = mmask[:, None] & kmask[None, :]
        w_mask = nmask[None, :] & kmask[:, None]

        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc = tl.dot(x_tile, w_tile, acc)

    # Add bias
    b_ptrs = b_ptr + rn
    b_val = tl.load(b_ptrs, mask=nmask, other=0.0)
    acc += b_val[None, :]

    # ReLU activation
    acc = tl.where(acc > 0, acc, tl.zeros((1, 1), dtype=acc.dtype))

    # Store output
    c_ptrs = c_ptr + rm[:, None] * N + rn[None, :]
    c_mask = mmask[:, None] & nmask[None, :]
    tl.store(c_ptrs, acc, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias
        self.linear = nn.Linear(in_features, out_features, bias)

    def forward(self, x):
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        w = self.linear.weight  # (N, K) = (out_features, in_features)
        b = self.linear.bias    # (N,)

        c = torch.empty((M, N), device=x.device, dtype=x.dtype)

        # Block sizes: ensure minimum 16 for tl.dot
        BM = 16 if M <= 16 else triton.next_power_of_2(M)
        BN = 16 if N <= 16 else triton.next_power_of_2(N)
        BK = 32

        # Cap block sizes
        BM = min(BM, 128)
        BN = min(BN, 128)
        BK = min(BK, 64)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

        _fused_linear_relu_kernel[grid](
            x, w, b, c,
            M, N, K,
            BM=BM, BN=BN, BK=BK,
        )

        return c
