import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N: tl.constexpr, M: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # x: [batch, N], w: [M, N], out: [batch, M]
    pid = tl.program_id(0)
    m_start = pid * BLOCK_M
    m_off = m_start + tl.arange(0, BLOCK_M)
    x = tl.load(x_ptr + m_off[:, None] * N + tl.arange(0, N)[None, :])
    acc = tl.zeros((BLOCK_M, M), dtype=tl.float32)
    for n0 in tl.range(0, M):
        w_row = tl.load(w_ptr + n0 * N + tl.arange(0, N))
        acc += x * w_row[None, :]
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
):
    # x: [batch, M], w: [N, M], out: [batch, N]
    pid = tl.program_id(0)
    m_start = pid * BLOCK_M
    m_off = m_start + tl.arange(0, BLOCK_M)
    x = tl.load(x_ptr + m_off[:, None] * M + tl.arange(0, M)[None, :])
    acc = tl.zeros((BLOCK_M, N), dtype=tl.float32)
    for n0 in tl.range(0, N):
        w_row = tl.load(w_ptr + n0 * M + tl.arange(0, M))
        acc += x * w_row[None, :]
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

        w1 = lin1.weight  # [out_features, in_features] = [M, N]
        b1 = lin1.bias    # [M]
        w2 = lin2.weight  # [in_features, out_features] = [N, M]
        b2 = lin2.bias    # [N]

        M = self.out_features  # 256
        N = self.in_features   # 128
        batch = x.shape[0]

        hidden = torch.empty((batch, M), device=x.device, dtype=torch.float32)
        BLOCK_M = 32
        grid1 = (batch // BLOCK_M,)
        _linear_relu_kernel[grid1](
            x, w1, b1, hidden,
            N=N, M=M, BLOCK_M=BLOCK_M,
            num_warps=4,
        )

        out = torch.empty((batch, N), device=x.device, dtype=torch.float32)
        grid2 = (batch // BLOCK_M,)
        _linear_clamp_kernel[grid2](
            hidden, w2, b2, out,
            N=N, M=M,
            self.clamp_min, self.clamp_max,
            BLOCK_M=BLOCK_M,
            num_warps=4,
        )
        return out
