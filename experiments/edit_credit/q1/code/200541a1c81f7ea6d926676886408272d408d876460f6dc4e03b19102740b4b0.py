import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_linear_glu_remainder_kernel(
    x_ptr, w_ptr, b_ptr, mod_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # N = out_features (half). The linear layer has 2*N output columns:
    # columns [0, N) are the gate, columns [N, 2N) are the value.
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]

    # gate weight rows: [0, N); value weight rows: [N, 2N)
    gate_w_ptrs = w_ptr + (offs_n[None, :] * K) + offs_k[:, None]
    value_w_ptrs = w_ptr + ((N + offs_n)[None, :] * K) + offs_k[:, None]

    gate_acc = tl.zeros((BM, BN), dtype=tl.float32)
    value_acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        gate_w = tl.load(gate_w_ptrs)
        value_w = tl.load(value_w_ptrs)
        gate_acc += tl.dot(x, gate_w)
        value_acc += tl.dot(x, value_w)
        x_ptrs += BK
        gate_w_ptrs += BK
        value_w_ptrs += BK

    gate_bias = tl.load(b_ptr + offs_n)
    value_bias = tl.load(b_ptr + N + offs_n)
    gate_acc += gate_bias[None, :]
    value_acc += value_bias[None, :]

    result = gate_acc * tl.sigmoid(value_acc)

    mod = tl.load(mod_ptr + offs_n)
    q = tl.floor(result / mod[None, :])
    result = result - q * mod[None, :]

    tl.store(out_ptr + (offs_m[:, None] * N) + offs_n[None, :], result,
             mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, modulation_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features * 2)
        self.modulation = nn.Parameter(torch.randn(modulation_shape))

    def forward(self, x):
        w = self.linear.weight  # (2*out, in)
        b = self.linear.bias    # (2*out,)
        mod = self.modulation   # (out,)

        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        BM, BN, BK = 64, 64, 32
        grid = ((M // BM) * (N // BN),)
        _fused_linear_glu_remainder_kernel[grid](
            x, w, b, mod, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
