import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_interleave_kernel(X, Out, M, N,
                                   BLOCK_N: tl.constexpr):
    # Fused ReLU + repeat_interleave(x, 2, dim=0).
    # Output has 2*M rows; out[2*i] == out[2*i+1] == relu(x[i]).
    # One program per output row, a full width-N tile each.
    row = tl.program_id(0)
    src = row // 2                       # which source row this output row copies

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    x = tl.load(X + src * N + offs_n, mask=mask_n, other=0.0)
    y = tl.maximum(x, 0.0)               # ReLU

    tl.store(Out + row * N + offs_n, y, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((2 * M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = max(16, triton.next_power_of_2(N))
        grid = (2 * M,)
        _relu_repeat_interleave_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
