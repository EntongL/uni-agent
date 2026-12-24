import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_selu_kernel(
    X_ptr, W1_ptr, W2_ptr, Bias_ptr, Out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # SELU constants
    SELU_SCALE: tl.constexpr = 1.0507009873554804934193349852946
    SELU_ALPHA: tl.constexpr = 1.1991079182927688333413557455211

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = rm < M
    mask_n = rn < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        mask_k = rk < K

        # Load X tile: (BLOCK_M, BLOCK_K)
        x_ptrs = X_ptr + rm[:, None] * K + rk[None, :]
        x_mask = mask_m[:, None] & mask_k[None, :]
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Load W1 tile: W1 shape is (N, K), we need (BLOCK_K, BLOCK_N) for dot
        w1_ptrs = W1_ptr + rn[None, :] * K + rk[:, None]
        w1_mask = mask_n[None, :] & mask_k[:, None]
        w1_tile = tl.load(w1_ptrs, mask=w1_mask, other=0.0)  # (BLOCK_K, BLOCK_N)

        # Load W2 tile: (BLOCK_K, BLOCK_N)
        w2_ptrs = W2_ptr + rn[None, :] * K + rk[:, None]
        w2_mask = mask_n[None, :] & mask_k[:, None]
        w2_tile = tl.load(w2_ptrs, mask=w2_mask, other=0.0)  # (BLOCK_K, BLOCK_N)

        # acc += x_tile @ (w1_tile + w2_tile)
        w_sum = w1_tile + w2_tile
        acc = tl.dot(x_tile, w_sum, acc)

    # Add bias: bias shape is (N,)
    bias_ptrs = Bias_ptr + rn
    bias_mask = mask_n
    bias = tl.load(bias_ptrs, mask=bias_mask, other=0.0)  # (BLOCK_N,)
    acc = acc + bias[None, :]

    # Apply SELU:
    # For x > 0: scale * x
    # For x <= 0: scale * alpha * (exp(x) - 1)
    pos_mask = acc > 0
    selu_pos = SELU_SCALE * acc
    selu_neg = SELU_SCALE * SELU_ALPHA * (tl.exp(acc) - 1.0)
    selu_out = tl.where(pos_mask, selu_pos, selu_neg)

    # Store output
    out_ptrs = Out_ptr + rm[:, None] * N + rn[None, :]
    out_mask = mask_m[:, None] & mask_n[None, :]
    tl.store(out_ptrs, selu_out, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bmm = nn.Bilinear(in_features, in_features, out_features)
        self.selu = nn.SELU()

    def forward(self, x):
        x_2d = x.contiguous()
        M, K = x_2d.shape
        N = self.out_features

        # Access Bilinear parameters positionally via parameters() generator
        # This returns Parameter objects in registration order
        # For nn.Bilinear: weight1 (N,K), weight2 (N,K), bias (N)
        all_params = list(self.bmm.parameters())
        W1 = all_params[0]
        W2 = all_params[1]
        bias = all_params[2]

        out = torch.empty((M, N), device=x_2d.device, dtype=x_2d.dtype)

        BLOCK_M = min(triton.next_power_of_2(M), 64)
        BLOCK_N = min(triton.next_power_of_2(N), 64)
        BLOCK_K = min(triton.next_power_of_2(K), 32)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bilinear_selu_kernel[grid](
            x_2d, W1, W2, bias, out,
            M, N, K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
