import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fc1_relu_softmax_hardtanh_kernel(
    x_ptr, w1_ptr, b1_ptr, h_ptr,
    M, K, NH,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    m = row * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m < M

    acc = tl.zeros((BLOCK_M, 1024), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + m[:, None] * K + k[None, :],
                    mask=m_mask[:, None] & (k[None, :] < K), other=0.0)
        b = tl.load(w1_ptr + k[:, None] * NH + tl.arange(0, 1024)[None, :],
                    mask=(k[:, None] < K) & (tl.arange(0, 1024)[None, :] < NH),
                    other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b1_ptr + tl.arange(0, 1024),
                   mask=tl.arange(0, 1024) < NH, other=0.0)
    h = acc + bias[None, :]
    h = tl.maximum(h, 0.0)  # relu

    row_max = tl.max(h, axis=1)
    e = tl.exp(h - row_max[:, None])
    e = tl.where(tl.arange(0, 1024)[None, :] < NH, e, 0.0)
    s = e / tl.sum(e, axis=1)[:, None]
    s = tl.minimum(tl.maximum(s, -1.0), 1.0)  # hardtanh

    tl.store(h_ptr + m[:, None] * 1024 + tl.arange(0, 1024)[None, :], s,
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
        b = tl.load(w2_ptr + k[:, None] * N + tl.arange(0, BLOCK_N)[None, :],
                    mask=(k[:, None] < K) & (tl.arange(0, BLOCK_N)[None, :] < N),
                    other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b2_ptr + tl.arange(0, BLOCK_N),
                   mask=tl.arange(0, BLOCK_N) < N, other=0.0)
    out = acc + bias[None, :]

    tl.store(out_ptr + m[:, None] * N + tl.arange(0, BLOCK_N)[None, :], out,
             mask=m_mask[:, None] & (tl.arange(0, BLOCK_N)[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self._N = hidden_size
        self._C = num_classes

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        K = x.shape[1]
        N = self._N
        C = self._C
        NH = N
        out = torch.empty((M, C), dtype=torch.float32, device=x.device)
        h = torch.empty((M, 1024), dtype=torch.float32, device=x.device)

        _fc1_relu_softmax_hardtanh_kernel[(M // 16,)](
            x, self.fc1.weight, self.fc1.bias, h,
            M, K, NH,
            BLOCK_M=16, BLOCK_K=64,
        )
        _fc2_kernel[(M // 16,)](
            h, self.fc2.weight, self.fc2.bias, out,
            M, C, 1024,
            BLOCK_M=16, BLOCK_N=16, BLOCK_K=64,
        )
        return out
