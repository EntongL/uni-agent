import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + offs_k
        a = tl.load(x_ptr + (offs_m[:, None] * K) + k_offs[None, :],
                    mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptr + (offs_n[None, :] * K) + k_offs[:, None],
                    mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, b)

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    out_ptr + (offs_m[:, None] * N) + offs_n[None, :]
    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _layer_norm_kernel(x_ptr, out_ptr, N, eps,
                       BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / N
    diff = x - mean
    var = tl.sum(diff * diff) / N
    y = diff / tl.sqrt(var + eps)
    tl.store(out_ptr + row * N + offs, y.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim):
        super().__init__()
        self.num_layers = num_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.layers = nn.ModuleDict(
            {f"layer{i}": nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)}
        )
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        for i in range(self.num_layers):
            layer = self.layers[f"layer{i"]
            weight = layer.weight
            bias = layer.bias
            M = x.shape[0]
            K = x.shape[1]
            N = weight.shape[0]
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BLOCK_M = 16
            BLOCK_N = 32
            BLOCK_K = 32
            grid = (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N),)
            _linear_kernel[grid](x, weight, bias, out, M, N, K,
                                 BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
            normed = torch.empty((M, N), device=x.device, dtype=x.dtype)
            BLOCK_N_LN = 128
            _layer_norm_kernel[(M,)](out, normed, N, self.eps, BLOCK_N=BLOCK_N_LN)
            x = normed
        return x
