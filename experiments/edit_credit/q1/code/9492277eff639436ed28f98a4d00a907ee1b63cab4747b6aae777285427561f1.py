import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    N, K1, K2,
    BLOCK_M: tl.constexpr,
    BLOCK_N1: tl.constexpr,
    BLOCK_K1: tl.constexpr,
    BLOCK_N2: tl.constexpr,
    BLOCK_K2: tl.constexpr,
):
    pid_n2 = tl.program_id(0)

    offs_m = tl.arange(0, BLOCK_M)
    m_mask = offs_m < 1

    # ---- fc1: x [M, K1] @ w1^T [K1, N] -> h [M, N], then tanh ----
    offs_n1 = tl.arange(0, BLOCK_N1)
    offs_k1 = tl.arange(0, BLOCK_K1)
    x_ptrs = x_ptr + offs_m[:, None] + offs_k1[None, :]
    w1_ptrs = w1_ptr + offs_n1[:, None] + offs_k1[None, :]
    h = tl.zeros((BLOCK_M, BLOCK_N1), dtype=tl.float32)
    for _ in range(0, K1, BLOCK_K1):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        bmat = tl.load(w1_ptrs)
        h = tl.dot(a, tl.trans(bmat), h)
        x_ptrs += BLOCK_K1
        w1_ptrs += BLOCK_K1
    bias1 = tl.load(b1_ptr + offs_n1).to(tl.float32)
    h += bias1[None, :]
    h = tl.math.tanh(h)

    # ---- fc2: h [M, N] @ w2^T [N, K2] -> out [M, K2], then logical_and ----
    offs_n2 = pid_n2 * BLOCK_N2 + tl.arange(0, BLOCK_N2)
    offs_k2 = tl.arange(0, BLOCK_K2)
    w2_ptrs = w2_ptr + offs_n2[:, None] + offs_k2[None, :]
    out = tl.zeros((BLOCK_M, BLOCK_N2), dtype=tl.float32)
    for _ in range(0, K2, BLOCK_K2):
        bmat2 = tl.load(w2_ptrs)
        out = tl.dot(h, tl.trans(bmat2), out)
        w2_ptrs += BLOCK_K2
    bias2 = tl.load(b2_ptr + offs_n2).to(tl.float32)
    out += bias2[None, :]

    res = (out > 0) & (out < 1)
    out_ptrs = out_ptr + offs_m[:, None] * K2 + offs_n2[None, :]
    tl.store(out_ptrs, res, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.tanh = nn.Tanh()
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def forward(self, x):
        x = x.contiguous().float()
        orig_shape = x.shape
        K1 = x.numel()
        x = x.reshape(1, K1)
        N = self.fc1.out_features
        K2 = self.fc2.out_features

        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias

        BLOCK_M = 16
        BLOCK_N1 = 64
        BLOCK_K1 = 32
        BLOCK_N2 = 64
        BLOCK_K2 = 64

        out = torch.empty(1, K2, device=x.device, dtype=torch.bool)
        grid = (K2 // BLOCK_N2,)
        _fused_kernel[grid](
            x, w1, b1, w2, b2, out,
            N, K1, K2,
            BLOCK_M=BLOCK_M, BLOCK_N1=BLOCK_N1, BLOCK_K1=BLOCK_K1,
            BLOCK_N2=BLOCK_N2, BLOCK_K2=BLOCK_K2,
        )
        return out.reshape(orig_shape)
