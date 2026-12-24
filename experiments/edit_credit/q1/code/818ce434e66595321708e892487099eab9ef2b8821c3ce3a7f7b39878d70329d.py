import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    # Each program handles one row.
    # Compute linear + tanh, then sort the row.
    pid = tl.program_id(0)

    n_idx = tl.arange(0, BN)

    # Compute result = tanh(x_row @ W^T + bias)
    result = tl.zeros((BN,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + tl.arange(0, BK)
        x_tile = tl.load(x_ptr + pid * K + k_idx)  # (BK,)
        w_tile = tl.load(w_ptr + n_idx[:, None] * K + k_idx[None, :])  # (BN, BK)
        result += tl.sum(w_tile * x_tile[None, :], axis=1)  # (BN,)

    bias = tl.load(b_ptr + n_idx)
    result = result + bias
    result = tl.math.tanh(result)

    # Sort using iterative min-extraction
    for i in range(0, BN):
        m = tl.min(result)
        tl.store(out_ptr + pid * N + i, m)
        min_pos = tl.argmin(result, axis=0)
        result = tl.where(n_idx == min_pos, float('inf'), result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        M = x.shape[0]
        N = self.out_features
        K = self.in_features

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        BN, BK = 512, 32
        grid = (M,)
        _fused_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            BN=BN, BK=BK,
            num_warps=4,
        )

        return out
