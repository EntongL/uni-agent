import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N: tl.constexpr, M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # x: [batch, N], w1: [M, N] (out x in), out: [batch, M]
    pid = tl.program_id(0)
    m_start = pid * BLOCK_M
    m_off = m_start + tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M, M), dtype=tl.float32)
    for n0 in range(0, N, BLOCK_N):
        n_off = n0 + tl.arange(0, BLOCK_N)
        x = tl.load(x_ptr + m_off[:, None] * N + n_off[None, :])  # [BLOCK_M, BLOCK_N]
        w = tl.load(w_ptr + tl.arange(0, M)[:, None] * N + n_off[None, :])  # [M, BLOCK_N]
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)  # [BLOCK_M, M]
    bias = tl.load(b_ptr + tl.arange(0, M))
    acc += bias[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(out_ptr + m_off[:, None] * M + tl.arange(0, M)[None, :], acc)


@triton.jit
def _linear_clamp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N: tl.constexpr, M: tl.constexpr,
    clamp_min, clamp_max,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # x: [batch, M] (hidden), w2: [N, M] (in x out), out: [batch, N]
    pid = tl.program_id(0)
    m_start = pid * BLOCK_M
    m_off = m_start + tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M, N), dtype=tl.float32)
    for m0 in range(0, M, BLOCK_N):
        m_off2 = m0 + tl.arange(0, BLOCK_N)
        x = tl.load(x_ptr + m_off[:, None] * M + m_off2[None, :])  # [BLOCK_M, BLOCK_N]
        w = tl.load(w_ptr + tl.arange(0, N)[:, None] * M + m_off2[None, :])  # [N, BLOCK_N]
        acc += tl.sum(x[:, :, None] * w[None, :, :], axis=1)  # [BLOCK_M, N]
    bias = tl.load(b_ptr + tl.arange(0, N))
    acc += bias[None, :]
    acc = tl.minimum(tl.maximum(acc, clamp_min), clamp_max)
    tl.store(out_ptr + m_off[:, None] * N + tl.arange(0, N)[None, :], acc)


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

        hidden = torch.empty((batch, M), device=x.device, dtype=torch.float32)
        BLOCK_M = 16
        grid1 = (batch // BLOCK_M,)
        _linear_relu_kernel[grid1](
            x, w1, b1, hidden,
            N=N, M=M, BLOCK_M=BLOCK_M, BLOCK_N=32,
            num_warps=4,
        )

        out = torch.empty((batch, N), device=x.device, dtype=torch.float32)
        grid2 = (batch // BLOCK_M,)
        _linear_clamp_kernel[grid2](
            hidden, w2, b2, out,
            N=N, M=M,
            clamp_min=self.clamp_min, clamp_max=self.clamp_max,
            BLOCK_M=BLOCK_M, BLOCK_N=32,
            num_warps=4,
        )
        return out
