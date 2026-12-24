import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_act_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                        M, N, K,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M

    # x is [M, K], w is [N, K] (nn.Linear weight), compute y = x @ w.T + b
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :],
                         mask=m_mask[:, None], other=0.0)
        w_tile = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(x_tile, tl.trans(w_tile))

    bias = tl.load(b_ptr + offs_n)
    y = acc + bias[None, :]
    # tanh then gelu
    y = tl.math.tanh(y)
    y = y * 0.5 * (1.0 + tl.math.erf(y * 0.7071067811865476))
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], y.to(x_ptr.dtype.element_ty),
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        x = x.contiguous()
        w = self.linear.weight.contiguous()
        b = self.linear.bias.contiguous()
        M, K = x.shape
        N = w.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 64, 64, 32
        grid = ((M // BM) * (N // BN),)
        _linear_act_kernel[grid](x, w, b, out, M, N, K,
                                 BM=BM, BN=BN, BK=BK)
        return out
