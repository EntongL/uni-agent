import torch
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_min_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    min_value1, min_value2,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one row of output
    pid = tl.program_id(0)
    m = pid

    if m >= M:
        return

    # Load x row: (BLOCK_K,)
    x_val = tl.load(x_ptr + m * K + tl.arange(0, BLOCK_K))

    # Compute output for all N columns
    # Assume w is stored as (K, N) on NPU: w[k, n]
    # result[n] = sum_k x[k] * w[k, n] + b[n]
    n_idx = tl.arange(0, BLOCK_N)
    w_val = tl.load(w_ptr + tl.arange(0, BLOCK_K)[:, None] * N + n_idx[None, :])
    b_val = tl.load(b_ptr + n_idx)

    result = tl.sum(x_val[:, None] * w_val, axis=0) + b_val

    # Apply clamp_min twice
    result = tl.maximum(result, min_value1)
    result = tl.maximum(result, min_value2)

    # Store output row
    tl.store(out_ptr + m * N + n_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features, min_value1, min_value2):
        super(ModelNew, self).__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        self.min_value1 = min_value1
        self.min_value2 = min_value2

    def forward(self, x):
        out = torch.empty(x.shape[0], self.linear.out_features, device=x.device, dtype=x.dtype)
        M, K = x.shape
        N = self.linear.out_features
        BLOCK_K = 64
        BLOCK_N = 128
        grid = (M,)
        _linear_clamp_min_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            self.min_value1, self.min_value2,
            BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N,
        )
        return out
