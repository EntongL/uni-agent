import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, out_ptr,
                   M, N, K,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # x: (M, K), w1: (N, K), b1: (N,), w2: (1, N), b2: (1,)
    # out = tanh(x @ w1.T + b1) / 2 @ w2.T + b2  -> (M, 1)
    pid = tl.program_id(0)
    m_start = pid * BM
    m_off = m_start + tl.arange(0, BM)
    m_mask = m_off < M

    # load x tile: (BM, BK)
    x_acc = tl.zeros((BM, BN), dtype=tl.float32)
    # compute h = x @ w1.T + b1  (BM, N)  -- N is small (64), do full
    # w1 is (N, K); we need x (M,K) @ w1.T (K,N)
    for k_start in range(0, K, BK):
        k_off = k_start + tl.arange(0, BK)
        k_mask = k_off < K
        x_tile = tl.load(x_ptr + m_off[:, None] * K + k_off[None, :],
                         mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # w1 tile: (BN, BK) -> we need (BK, BN)
        w1_tile = tl.load(w1_ptr + tl.arange(0, BN)[None, :] * K + k_off[:, None],
                          mask=k_mask[:, None], other=0.0)
        x_acc += tl.dot(x_tile, w1_tile)

    # add bias b1
    b1 = tl.load(b1_ptr + tl.arange(0, BN))
    h = x_acc + b1[None, :]
    # tanh / 2
    h = tl.math.tanh(h) / 2.0

    # out = h @ w2.T + b2 ; w2 is (1, N)
    w2 = tl.load(w2_ptr + tl.arange(0, BN))  # (BN,)
    b2 = tl.load(b2_ptr)
    result = tl.sum(h * w2[None, :], axis=1) + b2  # (BM,)

    tl.store(out_ptr + m_off, result, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.input_layer = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        w1 = self.input_layer.weight  # (N, K)
        b1 = self.input_layer.bias    # (N,)
        w2 = self.output_layer.weight  # (1, N)
        b2 = self.output_layer.bias    # (1,)

        M = x.shape[0]
        N = self.hidden_size
        K = self.input_size

        out = torch.empty((M, 1), device=x.device, dtype=torch.float32)

        BM = 64
        BN = 64
        BK = 32
        grid = ((M + BM - 1) // BM,)
        _fused_kernel[grid](x, w1, b1, w2, b2, out, M, N, K,
                            BM=BM, BN=BN, BK=BK)
        return out
