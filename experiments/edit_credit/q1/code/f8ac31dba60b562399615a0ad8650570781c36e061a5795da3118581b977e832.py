import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_clip_linear_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    M, N, K,
    clip_min, clip_max,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X_ptr.dtype.element_type)

    for k_start in range(0, K, BLOCK_K):
        rk = k_start + tl.arange(0, BLOCK_K)
        # Load X tile: (BLOCK_M, BLOCK_K)
        x_tile = tl.load(X_ptr + rm[:, None] * K + rk[None, :])
        # Apply SiLU: x * sigmoid(x)
        x_silu = x_tile * tl.sigmoid(x_tile)
        # Clip
        x_silu = tl.maximum(x_silu, clip_min)
        x_silu = tl.minimum(x_silu, clip_max)
        # Load W tile: (BLOCK_N, BLOCK_K) — W is (out_features, in_features)
        w_tile = tl.load(W_ptr + rn[:, None] * K + rk[None, :])
        # acc += x_silu @ w_tile^T  => (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N)
        acc += tl.dot(x_silu, tl.trans(w_tile))

    # Load bias: (BLOCK_N,)
    b_tile = tl.load(B_ptr + rn)
    acc = acc + b_tile[None, :]

    # Store output
    out_ptrs = OUT_ptr + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, acc)


class ModelNew(nn.Module):
    def __init__(self, input_features, output_features, clip_min, clip_max):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.linear = nn.Linear(input_features, output_features)

    def forward(self, x):
        M, K = x.shape
        N = self.linear.out_features
        x_contig = x.contiguous()
        w_contig = self.linear.weight.contiguous()
        b_contig = self.linear.bias.contiguous()

        out = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = min(triton.next_power_of_2(N), 128)
        BLOCK_K = min(triton.next_power_of_2(K), 64)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_clip_linear_kernel[grid](
            x_contig, w_contig, b_contig, out,
            M, N, K,
            self.clip_min, self.clip_max,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
