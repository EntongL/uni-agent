import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M, N, K,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    a = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=m_mask[:, None], other=0.0)
    b = tl.load(w_ptr + offs_n[None, :] * K + offs_k[:, None], mask=n_mask[None, :], other=0.0)
    acc = tl.dot(a, b)
    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    result = acc + bias[None, :]
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], result,
             mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _layer_norm_kernel(x_ptr, out_ptr, N, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / N
    diff = x - mean
    var = tl.sum(diff * diff) / N
    y = diff / tl.sqrt(var + eps)
    tl.store(out_ptr + row * N + offs, y, mask=mask)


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
            weight = layer.weight.to(torch.float32)
            bias = layer.bias.to(torch.float32)
            M = out.shape[0]
            K = out.shape[1]
            N = weight.shape[0]
            linear = torch.empty((M, N), device=out.device, dtype=torch.float32)
            grid = (M, N)
            _linear_kernel[grid](out, weight, bias, linear, M, N, K,
                                 BLOCK_M=64, BLOCK_N=64, BLOCK_K=128)
            normed = torch.empty((M, N), device=out.device, dtype=torch.float32)
            _layer_norm_kernel[(M,)](linear, normed, N, self.eps, BLOCK_N=128)
            out = normed
        return out
