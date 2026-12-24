import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, M,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # x: [M, N] (M=batch, N=in_features)
    # w: [M, N] (out_features x in_features) -> out: [M, M]
    pid = tl.program_id(0)
    m_start = pid * BLOCK_M
    # load x tile [BLOCK_M, N]
    m_off = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    x = tl.load(x_ptr + m_off[:, None] * N + tl.arange(0, N)[None, :],
                mask=m_mask[:, None], other=0.0)
    # accumulate over N
    acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)
    for n0 in range(0, N):
        w_row = tl.load(w_ptr + n0 * N + tl.arange(0, N))
        acc += x * w_row[None, :]
    # add bias
    bias = tl.load(b_ptr + tl.arange(0, N))
    acc += bias[None, :]
    # relu
    acc = tl.maximum(acc, 0.0)
    # store out [M, M]
    tl.store(out_ptr + m_off[:, None] * M + tl.arange(0, M)[None, :],
             acc, mask=m_mask[:, None])


@triton.jit
def _linear_clamp_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, M,
    clamp_min, clamp_max,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # x: [M, M] (hidden), w: [N, M] (in_features x out_features)
    # out: [M, N]
    pid = tl.program_id(0)
    m_start = pid * BLOCK_M
    m_off = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_off < M
    x = tl.load(x_ptr + m_off[:, None] * M + tl.arange(0, M)[None, :],
                mask=m_mask[:, None], other=0.0)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for n0 in range(0, M):
        w_row = tl.load(w_ptr + n0 * M + tl.arange(0, N))
        acc += x * w_row[None, :]
    bias = tl.load(b_ptr + tl.arange(0, N))
    acc += bias[None, :]
    acc = tl.minimum(tl.maximum(acc, clamp_min), clamp_max)
    tl.store(out_ptr + m_off[:, None] * N + tl.arange(0, N)[None, :],
             acc, mask=m_mask[:, None])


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
        relu = self.module_dict["relu"]
        lin2 = self.module_dict["linear2"]

        w1 = lin1.weight  # [out_features, in_features]
        b1 = lin1.bias    # [out_features]
        w2 = lin2.weight  # [in_features, out_features]
        b2 = lin2.bias    # [in_features]

        M = self.out_features  # 256
        N = self.in_features   # 128
        batch = x.shape[0]

        hidden = torch.empty((batch, M), device=x.device, dtype=torch.float32)
        BLOCK_M = 32
        grid1 = (batch // BLOCK_M,)
        _linear_relu_kernel[grid1](
            x, w1, b1, hidden,
            N, M,
            BLOCK_N=128, BLOCK_M=BLOCK_M,
            num_warps=4,
        )

        out = torch.empty((batch, N), device=x.device, dtype=torch.float32)
        grid2 = (batch // BLOCK_M,)
        _linear_clamp_kernel[grid2](
            hidden, w2, b2, out,
            N, M,
            self.clamp_min, self.clamp_max,
            BLOCK_N=128, BLOCK_M=BLOCK_M,
            num_warps=4,
        )
        return out
