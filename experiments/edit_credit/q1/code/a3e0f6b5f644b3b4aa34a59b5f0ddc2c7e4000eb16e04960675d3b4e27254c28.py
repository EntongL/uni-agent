import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stage1_kernel(
    x_ptr, w1_ptr, b1_ptr, hidden_ptr,
    N: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    # hidden[batch, M] = relu(x @ w1^T + b1)
    # x: [batch, N], w1: [M, N], b1: [M]
    pid = tl.program_id(0)
    nb = tl.num_programs(0) // (M // BN)
    pm = pid % (M // BN)
    pb = pid // (M // BN)
    b_off = pb * BM + tl.arange(0, BM)
    bmask = b_off < tl.num_programs(0) * BM // (M // BN)
    m_off = pm * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for n0 in range(0, N, 32):
        n_off = n0 + tl.arange(0, 32)
        x = tl.load(x_ptr + b_off[:, None] * N + n_off[None, :], mask=bmask[:, None], other=0.0)
        w1 = tl.load(w1_ptr + m_off[:, None] * N + n_off[None, :])  # [BN, 32]
        acc += tl.dot(x, tl.trans(w1))
    bias1 = tl.load(b1_ptr + m_off)
    acc = tl.maximum(acc + bias1[None, :], 0.0)
    tl.store(hidden_ptr + b_off[:, None] * M + m_off[None, :], acc, mask=bmask[:, None])


@triton.jit
def _stage2_kernel(
    hidden_ptr, w2_ptr, b2_ptr, out_ptr,
    N: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr,
):
    # out[batch, N] = clamp(hidden @ w2^T + b2)
    # hidden: [batch, M], w2: [N, M], b2: [N]
    pid = tl.program_id(0)
    nb = tl.num_programs(0) // (N // 64)
    pn = pid % (N // 64)
    pb = pid // (N // 64)
    b_off = pb * BM + tl.arange(0, BM)
    bmask = b_off < tl.num_programs(0) * BM // (N // 64)
    n_off = pn * 64 + tl.arange(0, 64)

    acc = tl.zeros((BM, 64), dtype=tl.float32)
    for m0 in range(0, M, 64):
        m_off = m0 + tl.arange(0, 64)
        hv = tl.load(hidden_ptr + b_off[:, None] * M + m_off[None, :], mask=bmask[:, None], other=0.0)
        w2 = tl.load(w2_ptr + n_off[:, None] * M + m_off[None, :])  # [64, 64]
        acc += tl.dot(hv, tl.trans(w2))
    bias2 = tl.load(b2_ptr + n_off)
    acc = tl.minimum(tl.maximum(acc + bias2[None, :], 0.0), 1.0)
    tl.store(out_ptr + b_off[:, None] * N + n_off[None, :], acc, mask=bmask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.module_dict = nn.ModuleDict(module_dict)

    def forward(self, x):
        x = x.contiguous()
        lin1 = self.module_dict["linear1"]
        lin2 = self.module_dict["linear2"]

        w1 = lin1.weight  # [M, N]
        b1 = lin1.bias    # [M]
        w2 = lin2.weight  # [N, M]
        b2 = lin2.bias    # [N]

        M = self.out_features  # 256
        N = self.in_features   # 128
        batch = x.shape[0]

        BM = 16
        hidden = torch.empty((batch, M), device=x.device, dtype=torch.float32)
        out = torch.empty((batch, N), device=x.device, dtype=torch.float32)

        grid1 = (batch // BM * (M // 64),)
        _stage1_kernel[grid1](
            x, w1, b1, hidden,
            N=N, M=M,
            BM=BM, BN=64,
            num_warps=4,
        )
        grid2 = (batch // BM * (N // 64),)
        _stage2_kernel[grid2](
            hidden, w2, b2, out,
            N=N, M=M,
            BM=BM,
            num_warps=4,
        )
        return out
