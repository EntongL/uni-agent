import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, OUT, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # X: (M, K), W: (N, K) row-major (torch.nn.Linear weight), B: (N,)
    # OUT: (M, N)
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_mask = (k0 + offs_k) < K
        x_ptrs = X + offs_m[:, None] * K + (k0 + offs_k)[None, :]
        w_ptrs = W + offs_n[:, None] * K + (k0 + offs_k)[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc += tl.dot(x, tl.trans(w))
    b = tl.load(B + offs_n, mask=n_mask, other=0.0)
    acc += b[None, :]
    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(OUT.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _tan_min_kernel(X, OUT, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.sin(x) / tl.cos(x)
    y = tl.minimum(y, 0.5)
    tl.store(OUT + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, input_size)

    def forward(self, x):
        w1 = self.fc1.weight
        b1 = self.fc1.bias
        w2 = self.fc2.weight
        b2 = self.fc2.bias
        dtype = x.dtype
        dev = x.device
        M = x.shape[0]

        # fc1: y1 = x @ w1.T + b1  -> (M, hidden)
        h1 = torch.empty((M, self.fc1.out_features), dtype=dtype, device=dev)
        self._run_linear(x, w1, b1, h1)

        # tan + minimum(., 0.5)
        h2 = torch.empty_like(h1)
        total = h1.numel()
        BLOCK = 256
        grid = (triton.cdiv(total, BLOCK),)
        _tan_min_kernel[grid](h1, h2, total, BLOCK=BLOCK)

        # fc2: out = h2 @ w2.T + b2 -> (M, input)
        out = torch.empty((M, self.fc2.out_features), dtype=dtype, device=dev)
        self._run_linear(h2, w2, b2, out)
        return out

    @staticmethod
    def _run_linear(x, w, b, out):
        M, K = x.shape
        N = w.shape[0]
        BM, BN, BK = 32, 32, 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_kernel[grid](x, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK, num_warps=4)
