import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # x: [M, K], w1: [N, K], b1: [N], w2: [1, N], b2: [1]
    # hidden[m, n] = tanh(sum_k x[m,k]*w1[n,k] + b1[n]) / 2
    # out[m] = sum_n hidden[m,n] * w2[n] + b2[0]
    pid = tl.program_id(0)
    m0 = pid * BM
    offs_m = m0 + tl.arange(0, BM)
    m_mask = offs_m < M
    # load x block [BM, K]
    offs_k = tl.arange(0, BK)
    x_block = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=m_mask[:, None], other=0.)
    # w1: [N, K]
    offs_n = tl.arange(0, BN)
    w1_block = tl.load(w1_ptr + offs_n[:, None] * K + offs_k[None, :])
    # hidden = x_block @ w1_block.T + b1
    hidden = tl.dot(x_block, tl.trans(w1_block)) + tl.load(b1_ptr + offs_n)[None, :]
    hidden = tl.math.tanh(hidden) / 2
    # out[m] = sum_n hidden[m,n] * w2[n] + b2[0]
    w2_block = tl.load(w2_ptr + offs_n)
    b2_val = tl.load(b2_ptr)
    result = tl.sum(hidden * w2_block[None, :], axis=1) + b2_val
    tl.store(out_ptr + offs_m, result, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        w1 = self.input_layer.weight
        b1 = self.input_layer.bias
        w2 = self.output_layer.weight
        b2 = self.output_layer.bias
        M = x.shape[0]
        N = self.hidden_size
        K = self.input_size
        out = torch.empty(M, 1, device=x.device, dtype=torch.float32)
        BM = 16
        BN = max(16, N)
        BK = max(16, K)
        grid = (triton.cdiv(M, BM),)
        _fused_kernel[grid](x, w1, b1, w2, b2, out, M, N, K, BM=BM, BN=BN, BK=BK)
        return out
