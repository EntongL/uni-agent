import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # Each program computes a BM x BN tile of the output.
    # GEMM is done element-wise (no tl.dot) to avoid TF32 precision loss.
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    num_m_tiles = (M + BM - 1) // BM
    num_n_tiles = N // BN
    total_tiles = num_m_tiles * num_n_tiles

    for tile_idx in range(pid, total_tiles, num_progs):
        pid_m = tile_idx // num_n_tiles
        pid_n = tile_idx % num_n_tiles

        m_start = pid_m * BM
        n_start = pid_n * BN

        m_off = m_start + tl.arange(0, BM)
        m_mask = m_off < M
        n_off = n_start + tl.arange(0, BN)

        # Compute dot product along K dimension element-wise
        # x is (M, N), W is (N, N), output is (M, N)
        # out[m, n] = sum_k x[m, k] * W[n, k] + b[n]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        BK: tl.constexpr = 16
        for k_start in range(0, N, BK):
            k_off = k_start + tl.arange(0, BK)
            # x_tile: (BM, BK)
            x_tile = tl.load(
                x_ptr + m_off[:, None] * N + k_off[None, :],
                mask=m_mask[:, None], other=0.0,
            )
            # w_tile: (BN, BK)
            w_tile = tl.load(
                w_ptr + n_off[:, None] * N + k_off[None, :],
            )
            # Compute sum_k x_tile[m,k] * w_tile[n,k]
            # x_tile[:, None, :] is (BM, 1, BK)
            # w_tile[None, :, :] is (1, BN, BK)
            # product is (BM, BN, BK)
            # sum over axis 2 gives (BM, BN)
            product = x_tile[:, None, :] * w_tile[None, :, :]
            acc += tl.sum(product, axis=2)

        # Add bias
        bias = tl.load(b_ptr + n_off)
        acc += bias[None, :]

        # Apply tanh then gelu
        t = tl.math.tanh(acc)
        gelu = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))

        # Store result
        tl.store(
            out_ptr + m_off[:, None] * N + n_off[None, :],
            gelu,
            mask=m_mask[:, None],
        )


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.empty_like(x)
        M = x.shape[0]
        N = self.linear.in_features
        BM = 16
        BN = 16
        grid = (256,)
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, BM=BM, BN=BN,
        )
        return out
