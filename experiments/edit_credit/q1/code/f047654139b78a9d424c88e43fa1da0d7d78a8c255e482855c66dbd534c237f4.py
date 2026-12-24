import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_bias_kernel(A, B, Bias, C, M, N, K,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    a_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    bias = tl.load(Bias + offs_n).to(tl.float32)
    acc = acc + bias[None, :]

    c_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(C.dtype.element_ty))


@triton.jit
def _layer_norm_kernel(X, Y, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    base = row * N
    x = tl.load(X + base + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd
    tl.store(Y + base + cols, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict()
        for i in range(num_layers):
            in_d = input_dim if i == 0 else hidden_dim
            lin = nn.Linear(in_d, hidden_dim)
            lin.weight = nn.Parameter(torch.empty(lin.weight.shape))
            lin.bias = nn.Parameter(torch.empty(lin.bias.shape))
            self.layers.add_module(f"layer{i}", lin)

    def _gemm(self, x, layer):
        w = layer.weight
        bias = layer.bias
        M, K = x.shape
        N = w.shape[0]
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 16
        BN = 16
        BK = 16
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        _gemm_bias_kernel[grid](x, w, bias, y, M, N, K, BM=BM, BN=BN, BK=BK)
        return y

    def _layer_norm(self, x, eps=1e-5):
        M, N = x.shape
        BLOCK_SIZE = triton.next_power_of_2(N)
        y = torch.empty_like(x)
        _layer_norm_kernel[(M,)](x, y, N, eps, BLOCK_SIZE=BLOCK_SIZE)
        return y

    def forward(self, x):
        for layer in self.layers.values():
            x = self._gemm(x, layer)
            x = self._layer_norm(x)
        return x
