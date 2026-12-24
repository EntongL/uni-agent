import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(X_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask)
    tl.store(X_ptr + offs, tl.maximum(x, 0.0), mask=mask)


@triton.jit
def _clamp_kernel(X_ptr, N, cmin, cmax, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, cmin), cmax)
    tl.store(X_ptr + offs, x, mask=mask)


@triton.jit
def _linear_kernel(X_ptr, W_ptr, B_ptr, Y_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = X_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is stored (N, K); we need W[n, k] = W_ptr[n*K + k]
    w_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        b = tl.load(w_ptrs, mask=(offs_n[:, None] < N) & (offs_k[None, :] < K), other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(B_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]

    y_ptrs = Y_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(y_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, module_dict):
        super().__init__()
        self.module_dict = nn.ModuleDict(module_dict)
        self.clamp_min = float(clamp_min)
        self.clamp_max = float(clamp_max)

    def forward(self, x):
        l1 = self.module_dict["linear1"]
        l2 = self.module_dict["linear2"]

        x2d = x.reshape(-1, x.shape[-1])
        M, K1 = x2d.shape
        W1 = l1.weight
        N1 = W1.shape[0]
        B1 = l1.bias

        h = torch.empty((M, N1), dtype=x2d.dtype, device=x2d.device)
        _linear_kernel[(M, N1)](x2d, W1, B1, h, M, N1, K1, BM=1, BN=1, BK=K1)

        hflat = h.reshape(-1)
        n1 = hflat.numel()
        _relu_kernel[(n1,)](hflat, n1, BLOCK=1)

        W2 = l2.weight
        N2 = W2.shape[0]
        B2 = l2.bias
        K2 = W2.shape[1]

        out = torch.empty((M, N2), dtype=x2d.dtype, device=x2d.device)
        _linear_kernel[(M, N2)](h, W2, B2, out, M, N2, K2, BM=1, BN=1, BK=K2)

        outflat = out.reshape(-1)
        n2 = outflat.numel()
        _clamp_kernel[(n2,)](outflat, n2, self.clamp_min, self.clamp_max, BLOCK=1)

        return outflat.reshape(x.shape)
