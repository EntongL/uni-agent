import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N: tl.constexpr, M: tl.constexpr,
    BM: tl.constexpr, BM_OUT: tl.constexpr, BN: tl.constexpr,
):
    # x: [batch, N], w1: [M, N] (out x in), out: [batch, M]
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)
    b_off = pid_b * BM + tl.arange(0, BM)
    o_off = pid_o * BM_OUT + tl.arange(0, BM_OUT)
    acc = tl.zeros((BM, BM_OUT), dtype=tl.float32)
    for n0 in range(0, N, BN):
        n_off = n0 + tl.arange(0, BN)
        x = tl.load(x_ptr + b_off[:, None] * N + n_off[None, :])  # [BM, BN]
        w = tl.load(w_ptr + o_off[:, None] * N + n_off[None, :])  # [BM_OUT, BN]
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)  # [BM, BM_OUT]
    bias = tl.load(b_ptr + o_off)
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + b_off[:, None] * M + o_off[None, :], acc)


@triton.jit
def _linear_clamp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N: tl.constexpr, M: tl.constexpr,
    clamp_min, clamp_max,
    BM: tl.constexpr, BM_OUT: tl.constexpr, BN: tl.constexpr,
):
    # x: [batch, M] (hidden), w2: [N, M] (in x out), out: [batch, N]
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)
    b_off = pid_b * BM + tl.arange(0, BM)
    o_off = pid_o * BM_OUT + tl.arange(0, BM_OUT)
    acc = tl.zeros((BM, BM_OUT), dtype=tl.float32)
    for m0 in range(0, M, BN):
        m_off = m0 + tl.arange(0, BN)
        x = tl.load(x_ptr + b_off[:, None] * M + m_off[None, :])  # [BM, BN]
        w = tl.load(w_ptr + o_off[:, None] * M + m_off[None, :])  # [BM_OUT, BN]
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)  # [BM, BM_OUT]
    bias = tl.load(b_ptr + o_off)
    acc += bias[None, :]
    acc = tl.minimum(tl.maximum(acc, clamp_min), clamp_max)
    tl.store(out_ptr + b_off[:, None] * N + o_off[None, :], acc)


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
        BM_OUT = 64
        BN = 32
        hidden = torch.empty((batch, M), device=x.device, dtype=torch.float32)
        grid1 = (batch // BM, M // BM_OUT)
        _linear_relu_kernel[grid1](
            x, w1, b1, hidden,
            N=N, M=M, BM=BM, BM_OUT=BM_OUT, BN=BN,
            num_warps=4,
        )

        out = torch.empty((batch, N), device=x.device, dtype=torch.float32)
        grid2 = (batch // BM, N // BM_OUT)
        _linear_clamp_kernel[grid2](
            hidden, w2, b2, out,
            N=N, M=M,
            clamp_min=self.clamp_min, clamp_max=self.clamp_max,
            BM=BM, BM_OUT=BM_OUT, BN=BN,
            num_warps=4,
        )
        return out
