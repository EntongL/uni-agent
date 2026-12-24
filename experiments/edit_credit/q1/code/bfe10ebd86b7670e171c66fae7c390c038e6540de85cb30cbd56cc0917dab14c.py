import torch
import torch.nn as nn
import triton
import triton.language as tl


# SELU constants (must be constexpr to be visible inside @jit)
_SCALE: tl.constexpr = 1.0507009873554804934193349852946
_ALPHA: tl.constexpr = 1.6732632423543772840177697514345
_BETA: tl.constexpr = 0.0


@triton.jit
def _selu_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    pos = x > 0.0
    # y = scale * (x if x>0 else alpha*exp(x) - beta)
    y = tl.where(pos, x, _ALPHA * tl.exp(x) - _BETA)
    y = _SCALE * y
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _hard_swish_kernel(X, Y, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # hardsigmoid(x) = clamp(x/6 + 0.5, 0, 1)
    hs = tl.minimum(tl.maximum(x * (1.0 / 6.0) + 0.5, 0.0), 1.0)
    y = x * hs
    tl.store(Y + offs, y, mask=mask)


@triton.jit
def _linear_kernel(A, B, C, M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    # B is [N, K] (torch Linear weight), so B[n, k]
    b_ptrs = B + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK

    # add bias
    bias = tl.load(C + offs_n)
    acc = acc + bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=mask_m[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Register weight/bias like the reference so device transfer works.
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        with torch.no_grad():
            bound = (1.0 / in_features) ** 0.5
            torch.nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.out_features
        dev = x.device

        # 1) SELU
        selu_out = torch.empty_like(x)
        n_elem = M * K
        BLOCK = 1024
        _selu_kernel[(triton.cdiv(n_elem, BLOCK),)](x, selu_out, n_elem, BLOCK=BLOCK)

        # 2) Linear (matmul + bias)
        linear_out = torch.empty(M, N, device=dev, dtype=x.dtype)
        BM = 32
        BN = 32
        BK = 32
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _linear_kernel[grid](selu_out, self.weight, self.bias, M, N, K,
                             BM=BM, BN=BN, BK=BK)

        # 3) hard_swish
        out = torch.empty_like(linear_out)
        n_out = M * N
        BLOCK2 = 1024
        _hard_swish_kernel[(triton.cdiv(n_out, BLOCK2),)](linear_out, out, n_out, BLOCK=BLOCK2)
        return out
