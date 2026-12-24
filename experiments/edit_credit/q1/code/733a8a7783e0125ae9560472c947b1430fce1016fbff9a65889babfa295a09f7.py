import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                   M, N, K, L,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x: [M, K], w1: [N, K], b1: [N]
    # w2: [L, N], b2: [L]
    # out[m, l] = sum_n (softplus(sum_k x[m,k]*w1[n,k] + b1[n]) / 2) * w2[l, n] + b2[l]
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
    for n_start in range(0, N, BN):
        n_idx = n_start + tl.arange(0, BN)
        h_acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(0, K, BK):
            k_idx = k_start + tl.arange(0, BK)
            x_tile = tl.load(x_ptr + m_idx[:, None] * K + k_idx[None, :],
                             mask=m_mask[:, None], other=0.0)
            w1_tile = tl.load(w1_ptr + n_idx[:, None] * K + k_idx[None, :])
            h_acc += tl.dot(x_tile, tl.trans(w1_tile))
        b1 = tl.load(b1_ptr + n_idx)
        h_acc += b1[None, :]
        h = tl.log(1.0 + tl.exp(h_acc)) * 0.5
        w2_tile = tl.load(w2_ptr + l_idx[:, None] * N + n_idx[None, :])
        acc += tl.dot(h, tl.trans(w2_tile))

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

        out = torch.empty((M, L), device=x.device, dtype=torch.float32)

        BM, BN, BK = 64, 64, 64
        grid = (M // BM) * (L // BN)
        _fused_kernel[(grid,)](x, w1, b1, w2, b2, out, M, N, K, L,
                               BM=BM, BN=BN, BK=BK)

        return out
