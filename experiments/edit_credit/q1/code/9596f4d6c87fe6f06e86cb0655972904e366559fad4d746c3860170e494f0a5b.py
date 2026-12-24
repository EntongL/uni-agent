import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_tanh_gelu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N,  # input_features (also output features)
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    m_start = pid_m * BM
    n_start = pid_n * BN

    # pointers for x tile [BM, BK]
    x_off_m = m_start + tl.arange(0, BM)
    x_mask_m = x_off_m < N

    # accumulate
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, N, BK):
        k_off = k_start + tl.arange(0, BK)
        # x is [N, N] row-major: x[m, k]
        x_tile = tl.load(
            x_ptr + x_off_m[:, None] * N + k_off[None, :],
            mask=x_mask_m[:, None], other=0.0,
        )
        # w is [N, N] row-major: linear y = x @ W^T + b
        # W^T[n, k] = W[n, k] -> we need W[n, k] for n in [n_start, n_start+BN)
        n_off = n_start + tl.arange(0, BN)
        w_tile = tl.load(
            w_ptr + n_off[:, None] * N + k_off[None, :],
        )
        # acc += x_tile @ w_tile^T  -> [BM, BK] @ [BK, BN]
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # add bias
    n_off = n_start + tl.arange(0, BN)
    bias = tl.load(b_ptr + n_off)
    acc += bias[None, :]

    # tanh
    t = tl.math.tanh(acc)
    # gelu (tanh approximation? reference uses F.gelu default = erf-based)
    # F.gelu default: 0.5 * x * (1 + erf(x / sqrt(2)))
    # Use erf-based gelu to match reference exactly
    gelu = 0.5 * t * (1.0 + tl.math.erf(t * 0.7071067811865476))

    # store
    out_off_m = m_start + tl.arange(0, BM)
    out_off_n = n_start + tl.arange(0, BN)
    tl.store(
        out_ptr + out_off_m[:, None] * N + out_off_n[None, :],
        gelu,
        mask=x_mask_m[:, None],
    )


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.input_features = input_features
        # Match reference: nn.Linear(input_features, input_features)
        # We need to initialize weight and bias the same way nn.Linear does
        # but since the evaluator provides the init, we just create the params
        self.linear_weight = nn.Parameter(torch.empty(input_features, input_features))
        self.linear_bias = nn.Parameter(torch.empty(input_features))
        # Initialize like nn.Linear
        import math
        bound = 1 / math.sqrt(input_features)
        torch.nn.init.uniform_(self.linear_weight, -bound, bound)
        torch.nn.init.uniform_(self.linear_bias, -bound, bound)

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.input_features
        BM = 32
        BN = 32
        BK = 32
        grid = ( (N // BM) * (N // BN), )
        _linear_tanh_gelu_kernel[grid](
            x, self.linear_weight, self.linear_bias, out,
            N, BM=BM, BN=BN, BK=BK,
        )
        return out
