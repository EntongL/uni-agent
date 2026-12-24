import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def min_sigmoid_kernel(X, Out, N_COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N_COLS
    vals = tl.load(X + row * N_COLS + cols, mask=mask, other=float('inf'))
    result = tl.min(vals)
    # sigmoid: 1 / (1 + exp(-x))
    out_val = 1.0 / (1.0 + tl.exp(-result))
    tl.store(Out + row, out_val)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty(x.shape[0], dtype=x.dtype, device=x.device)
        block_size = max(16, triton.next_power_of_2(self.in_features))
        grid = (x.shape[0],)
        min_sigmoid_kernel[grid](x, out, self.in_features, BLOCK=block_size)
        return out
