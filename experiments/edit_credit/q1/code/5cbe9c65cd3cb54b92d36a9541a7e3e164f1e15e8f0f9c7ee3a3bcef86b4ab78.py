import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x: [M, K], w1: [N, K], b1: [N]  -> h = softplus(x @ w1.T + b1) / 2
    # w2: [L, N], b2: [L] -> out = h @ w2.T + b2
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    # load x tile [BM, BK] and accumulate h [BM, BN]
    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    m_mask = m_idx < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_idx = k_start + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :],
                         mask=m_mask[:, None], other=0.0)
        # w1 is [N, K], load [BN, BK]
        w1_tile = tl.load(w1_ptr + n_idx[:, None] * K + k_idx[None, :])
        acc += tl.dot(x_tile, tl.trans(w1_tile))

    # add bias b1 [N]
    b1 = tl.load(b1_ptr + n_idx)
    acc += b1[None, :]
    # softplus: log(1 + exp(acc)), numerically stable
    h = tl.log(1.0 + tl.exp(acc)) * 0.5  # div by 2.0

    # now compute out tile: h [BM, BN] @ w2.T [BN, L] ... but we only have BN slice of N
    # We need full h row to multiply by w2. Instead do second GEMM over N.
    # out[m, l] = sum_n h[m, n] * w2[l, n] + b2[l]
    # This kernel computes a [BM, BN] slice of h; we need to accumulate over all n.
    # Simpler: store h to global, then second kernel. But let's do it in one pass
    # by looping over n for the second gemm. Actually h depends on full K gemm which
    # we already have for this n-slice only. We need full h [BM, N].
    # Recompute: for this m-block, compute full h [BM, N] then gemm with w2.
    # That's expensive. Instead use two kernels.


@triton.jit
def _gemm1_kernel(x_ptr, w1_ptr, b1_ptr, h_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    m_idx = m_start + tl.arange(0, BM)
    n_idx = n_start + tl.arange(0, BN)
    m_mask = m_idx < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_idx = k_start + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :],
                         mask=m_mask[:, None], other=0.0)
        w1_tile = tl.load(w1_ptr + n_idx[:, None] * K + k_idx[None, :])
        acc += tl.dot(x_tile, tl.trans(w1_tile))

    b1 = tl.load(b1_ptr + n_idx)
    acc += b1[None, :]
    h = tl.log(1.0 + tl.exp(acc)) * 0.5
    tl.store(h_ptr + m_idx[:, None] * N + n_idx[None, :], h,
             mask=m_mask[:, None])


@triton.jit
def _gemm2_kernel(h_ptr, w2_ptr, b2_ptr, out_ptr,
                   M, N, L,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_l = L // BN
    pid_m = pid // num_l
    pid_l = pid % num_l

    m_start = pid_m * BM
    l_start = pid_l * BN

    m_idx = m_start + tl.arange(0, BM)
    l_idx = l_start + tl.arange(0, BN)
    m_mask = m_idx < M

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for n_start in range(0, N, BK):
        n_idx = n_start + tl.arange(0, BK)
        h_tile = tl.load(h_ptr + m_idx[:, None] * N + n_idx[None, :],
                         mask=m_mask[:, None], other=0.0)
        # w2 is [L, N], load [BN, BK]
        w2_tile = tl.load(w2_ptr + l_idx[:, None] * N + n_idx[None, :])
        acc += tl.dot(h_tile, tl.trans(w2_tile))

    b2 = tl.load(b2_ptr + l_idx)
    acc += b2[None, :]
    tl.store(out_ptr + m_idx[:, None] * L + l_idx[None, :], acc,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size
        L = self.output_size

        w1 = self.fc1.weight  # [N, K]
        b1 = self.fc1.bias    # [N]
        w2 = self.fc2.weight  # [L, N]
        b2 = self.fc2.bias    # [L]

        h = torch.empty((M, N), device=x.device, dtype=torch.float32)
        out = torch.empty((M, L), device=x.device, dtype=torch.float32)

        BM, BN, BK = 64, 64, 64
        grid1 = ((M // BM) * (N // BN),)
        _gemm1_kernel[(grid1,)](x, w1, b1, h, M, N, K,
                                BM=BM, BN=BN, BK=BK)

        BM2, BN2, BK2 = 64, 64, 64
        grid2 = ((M // BM2) * (L // BN2),)
        _gemm2_kernel[(grid2,)](h, w2, b2, out, M, N, L,
                                BM=BM2, BN=BN2, BK=BK2)

        return out
