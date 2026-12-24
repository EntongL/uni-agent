import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_relu_softmax_hardtanh_kernel(
    x_ptr, w1_ptr, b1_ptr, h_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    m = row * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m < M

    # accumulate x @ W1^T  (W1 is [N, K])
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + m[:, None] * K + k[None, :],
                    mask=m_mask[:, None] & (k[None, :] < K), other=0.0)
        b = tl.load(w1_ptr + (k0 + tl.arange(0, BLOCK_K))[None, :] * N +
                    tl.arange(0, BLOCK_N)[:, None],
                    mask=(k0 + tl.arange(0, BLOCK_K))[None, :] < K, other=0.0)
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(b1_ptr + tl.arange(0, BLOCK_N))
    h = acc + bias[None, :]
    h = tl.maximum(h, 0.0)  # relu

    # softmax over full N (N=500 fits in one block)
    row_max = tl.max(h, axis=1)
    e = tl.exp(h - row_max[:, None])
    s = e / tl.sum(e, axis=1)[:, None]
    # hardtanh clamp to [-1, 1]
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)

    tl.store(h_ptr + m[:, None] * N + tl.arange(0, BLOCK_N)[None, :], s,
             mask=m_mask[:, None])


@triton.jit
def _fc2_kernel(
    h_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    m = row * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(h_ptr + m[:, None] * K + k[None, :],
                    mask=m_mask[:, None] & (k[None, :] < K), other=0.0)
        b = tl.load(w2_ptr + (k0 + tl.arange(0, BLOCK_K))[None, :] * N +
                    tl.arange(0, BLOCK_N)[:, None],
                    mask=(k0 + tl.arange(0, BLOCK_K))[None, :] < K, other=0.0)
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(b2_ptr + tl.arange(0, BLOCK_N))
    out = acc + bias[None, :]

    tl.store(out_ptr + m[:, None] * N + tl.arange(0, BLOCK_N)[None, :], out,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.w1 = torch.randn(hidden_size, input_size, dtype=torch.float32) * 0.01
        self.b1 = torch.zeros(hidden_size, dtype=torch.float32)
        self.w2 = torch.randn(num_classes, hidden_size, dtype=torch.float32) * 0.01
        self.b2 = torch.zeros(num_classes, dtype=torch.float32)

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = self.input_size
        N = self.hidden_size
        C = self.num_classes

        h = torch.empty((M, N), dtype=torch.float32, device=x.device)
        out = torch.empty((M, C), dtype=torch.float32, device=x.device)

        BM = 16
        _fc1_relu_softmax_hardtanh_kernel[(M // BM,)](
            x, self.w1, self.b1, h, M, N, K,
            BLOCK_M=BM, BLOCK_N=N, BLOCK_K=64,
        )
        _fc2_kernel[(M // BM,)](
            h, self.w2, self.b2, out, M, C, N,
            BLOCK_M=BM, BLOCK_N=C, BLOCK_K=64,
        )
        return out
