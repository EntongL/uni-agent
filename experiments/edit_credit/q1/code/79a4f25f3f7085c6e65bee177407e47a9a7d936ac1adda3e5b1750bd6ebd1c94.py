import torch
import triton
import triton.language as tl


@triton.jit
def _linear_clamp_min_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    min_value1, min_value2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program computes a BLOCK_M x BLOCK_N tile of the output
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    m_start = pid_m * BLOCK_M
    n_start = pid_n * BLOCK_N

    m_idx = m_start + tl.arange(0, BLOCK_M)
    n_idx = n_start + tl.arange(0, BLOCK_N)

    m_mask = m_idx < M
    n_mask = n_idx < N

    # Load x tile: BLOCK_M x BLOCK_K
    x_ptrs = x_ptr + m_idx[:, None] * K + tl.arange(0, BLOCK_K)[None, :]
    x_mask = m_mask[:, None]
    x_val = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # Load w tile: BLOCK_K x BLOCK_N (w is N x K, so w[n, k])
    w_ptrs = w_ptr + n_idx[None, :] * K + tl.arange(0, BLOCK_K)[:, None]
    w_mask = n_mask[None, :]
    w_val = tl.load(w_ptrs, mask=w_mask, other=0.0)

    # Compute dot product
    result = tl.dot(x_val, w_val)

    # Load bias
    b_ptrs = b_ptr + n_idx
    b_val = tl.load(b_ptrs, mask=n_mask, other=0.0)
    result += b_val[None, :]

    # Apply clamp_min twice
    result = tl.maximum(result, min_value1)
    result = tl.maximum(result, min_value2)

    # Store output
    out_ptrs = out_ptr + m_idx[:, None] * N + n_idx[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptrs, result, mask=out_mask)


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
        BLOCK_M = 16
        BLOCK_N = 32
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _linear_clamp_min_kernel[grid](
            x, self.linear.weight, self.linear.bias, out,
            M, N, K,
            self.min_value1, self.min_value2,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
