import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # Grid is fixed at 256 programs, loop with tl.num_programs(0)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    # Total tiles: (M/BM) * (N/BN)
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

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(0, N, BK):
            k_off = k_start + tl.arange(0, BK)
            x_tile = tl.load(
                x_ptr + m_off[:, None] * N + k_off[None, :],
                mask=m_mask[:, None], other=0.0,
            )
            n_off = n_start + tl.arange(0, BN)
            w_tile = tl.load(
                w_ptr + n_off[:, None] * N + k_off[None, :],
            )
            acc += tl.dot(x_tile, tl.trans(w_tile))

        n_off = n_start + tl.arange(0, BN)
        bias = tl.load(b_ptr + n_off)
        acc += bias[None, :]

        t = tl.math.tanh(acc)
        gelu = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))

        out_off_m = m_start + tl.arange(0, BM)
        out_off_n = n_start + tl.arange(0, BN)
        tl.store(
            out_ptr + out_off_m[:, None] * N + out_off_n[None, :],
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
        BM = 32
        BN = 32
        BK = 32
        grid = (256,)
        _linear_tanh_gelu_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, BM=BM, BN=BN, BK=BK,
        )
        return out
