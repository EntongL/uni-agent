import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(X, W, B, Out, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        a = tl.load(X + offs_m[:, None] * K + offs_k[None, :],
                    mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # W is [N, K]; we need W[offs_n, offs_k]
        b = tl.load(W + offs_n[:, None] * K + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc += tl.dot(a, tl.trans(b))

    bias = tl.load(B + offs_n, mask=mask_n, other=0.0)
    acc += bias[None, :]
    out = acc.to(Out.dtype.element_ty)
    tl.store(Out + offs_m[:, None] * N + offs_n[None, :], out,
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _tanh_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # tanh via exp: tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e = tl.exp(2.0 * x)
    y = (e - 1.0) / (e + 1.0)
    tl.store(Out + offs, y, mask=mask)


@triton.jit
def _logical_and_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    res = (x > 0.0) & (x < 1.0)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, intermediate_size):
        super().__init__()
        self.input_size = input_size
        self.intermediate_size = intermediate_size
        self.fc1 = nn.Linear(input_size, intermediate_size)
        self.tanh = nn.Tanh()
        self.fc2 = nn.Linear(intermediate_size, input_size)

    def forward(self, x):
        dev = x.device
        M = x.shape[0]
        x2d = x.reshape(M, self.input_size)

        h1 = torch.empty(M, self.intermediate_size, device=dev, dtype=x2d.dtype)
        self._linear(x2d, self.fc1, h1)

        t = torch.empty(M, self.intermediate_size, device=dev, dtype=x2d.dtype)
        self._tanh(h1, t)

        h2 = torch.empty(M, self.input_size, device=dev, dtype=x2d.dtype)
        self._linear(t, self.fc2, h2)

        out = torch.empty(M, self.input_size, device=dev, dtype=torch.bool)
        self._logical_and(h2, out)
        return out

    def _linear(self, x, lin, out):
        M = x.shape[0]
        N = lin.weight.shape[0]
        K = x.shape[1]
        BM = 16 if M <= 16 else 32
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_kernel[grid](x, lin.weight, lin.bias, out, M, N, K,
                             BM=BM, BN=BN, BK=BK)

    def _tanh(self, x, out):
        N = x.numel()
        BLOCK = 128
        _tanh_kernel[(triton.cdiv(N, BLOCK),)](x, out, N, BLOCK=BLOCK)

    def _logical_and(self, x, out):
        N = x.numel()
        BLOCK = 128
        _logical_and_kernel[(triton.cdiv(N, BLOCK),)](x, out, N, BLOCK=BLOCK)
