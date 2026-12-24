import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_where_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    temperature,
    threshold,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x = x / temperature
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    out = exp / tl.sum(exp, axis=0)
    out = tl.where(out > threshold, out, 0.0)
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold, temperature):
        super().__init__()
        self.temperature = temperature
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _softmax_where_kernel[grid](
            x,
            out,
            M,
            N,
            self.temperature,
            self.threshold,
            BLOCK_N=BLOCK_N,
        )
        return out
