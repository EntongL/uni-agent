import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_layernorm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M, N, K, eps,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & (offs_k[None, :] < K), other=0.0)
        b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None],
                    mask=n_mask[None, :] & (offs_k[:, None] < K), other=0.0)
        acc = tl.dot(a, b)
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    y = acc + bias[None, :]
    mean = tl.sum(y, axis=1) / N
    diff = y - mean[:, None]
    var = tl.sum(diff * diff, axis=1) / N
    normed = diff / tl.sqrt(var + eps)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], normed,
             mask=m_mask[:, None] & n_mask[None, :])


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
        x = x.contiguous().to(torch.float32)
        out = x
        for i in range(self.num_layers):
            layer = self.layers[f"layer{i}"]
            weight = layer.weight.contiguous().to(torch.float32)
            bias = layer.bias.contiguous().to(torch.float32)
            M = out.shape[0]
            K = out.shape[1]
            N = weight.shape[0]
            normed = torch.empty((M, N), device=out.device, dtype=torch.float32)
            _gemm_layernorm_kernel[(M,)](out, weight, bias, normed, M, N, K, self.eps,
                                         BLOCK_M=64, BLOCK_N=64, BLOCK_K=64)
            out = normed
        return out
