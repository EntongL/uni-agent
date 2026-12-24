import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_min_2d_kernel(
    x_ptr, out_ptr,
    M, N,
    min_value1, min_value2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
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

    ptrs = x_ptr + m_idx[:, None] * N + n_idx[None, :]
    mask = m_mask[:, None] & n_mask[None, :]
    val = tl.load(ptrs, mask=mask, other=0.0)
    val = tl.maximum(val, min_value1)
    val = tl.maximum(val, min_value2)
    tl.store(out_ptr + m_idx[:, None] * N + n_idx[None, :], val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features, min_value1, min_value2):
        super(ModelNew, self).__init__()
        self.linear = torch.nn.Linear(in_features, out_features)
        self.min_value1 = min_value1
        self.min_value2 = min_value2

    def forward(self, x):
        # Compute linear using PyTorch (handles NPU layout correctly)
        linear_out = torch.nn.functional.linear(x, self.linear.weight, self.linear.bias)
        # Apply clamps using Triton kernel
        out = torch.empty_like(linear_out)
        M, N = linear_out.shape
        BLOCK_M = 16
        BLOCK_N = 128
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _clamp_min_2d_kernel[grid](
            linear_out, out,
            M, N,
            self.min_value1, self.min_value2,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
