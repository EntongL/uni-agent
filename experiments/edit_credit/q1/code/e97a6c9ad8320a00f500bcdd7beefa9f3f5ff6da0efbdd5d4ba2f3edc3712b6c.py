import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_where_kernel(
    X, Out,
    threshold, temperature,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Grid over rows. Each program handles BLOCK_M rows across the full N.
    pid = tl.program_id(0)
    row_start = pid * BLOCK_M
    rows = row_start + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)

    row_mask = rows < M
    col_mask = cols < N
    mask = row_mask[:, None] & col_mask[None, :]

    # Keep the division in the input (fp16) dtype to mirror the reference.
    x = tl.load(X + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)
    x = x / temperature

    # softmax along dim 1 (columns)
    x_max = tl.max(x, axis=1)
    x = x - x_max[:, None]
    exp = tl.math.exp(x)
    denom = tl.sum(exp, axis=1)
    probs = exp / denom[:, None]

    out = tl.where(probs > threshold, probs, 0.0)
    tl.store(Out + rows[:, None] * N + cols[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold, temperature):
        super().__init__()
        self.input_features = input_features
        self.threshold = threshold
        self.temperature = temperature

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        # Match the reference input precision (fp16) for the division step.
        x16 = x.to(torch.float16)
        out16 = out.to(torch.float16)
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_M = 4
        grid = (triton.cdiv(M, BLOCK_M),)
        _softmax_where_kernel[grid](
            x16, out16,
            self.threshold, self.temperature,
            M, N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
