import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(
    x_ptr, out_ptr,
    M, K,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Each program handles BLOCK_SIZE rows (tokens); each row has K columns.
    # Reference: out = cumsum(relu(x), dim=1)  -> same shape as x, [M, K].
    # K (in_features) is a power of two, so tl.cumsum over the column axis works.
    pid = tl.program_id(0)
    row = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    col = tl.arange(0, BLOCK_K)
    m_mask = row < M

    ptrs = x_ptr + row[:, None] * K + col[None, :]
    x = tl.load(ptrs, mask=m_mask[:, None], other=0.0)

    x = tl.maximum(x, 0.0)              # ReLU
    x = tl.cumsum(x, axis=1)            # inclusive prefix sum along dim=1

    tl.store(out_ptr + row[:, None] * K + col[None, :], x, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x2d = x.contiguous()
        M, K = x2d.shape
        out = torch.empty_like(x2d)

        BLOCK_SIZE = 16
        BLOCK_K = K  # K == in_features == 128, a power of two

        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _relu_cumsum_kernel[grid](
            x2d, out,
            M, K,
            BLOCK_SIZE=BLOCK_SIZE,
            BLOCK_K=BLOCK_K,
        )
        return out
