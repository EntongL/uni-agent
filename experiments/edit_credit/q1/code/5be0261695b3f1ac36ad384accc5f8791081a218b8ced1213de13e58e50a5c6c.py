import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_where_kernel(
    x_ptr,
    out_ptr,
    threshold,
    temperature,
    N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf')).to(tl.float32)
    x = x / temperature
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    p = e / s
    out = tl.where(p > threshold, p, 0.0)
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, threshold, temperature):
        super(ModelNew, self).__init__()
        self.threshold = threshold
        self.temperature = temperature

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(cols)
        _softmax_where_kernel[(rows,)](
            x,
            out,
            self.threshold,
            self.temperature,
            cols,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
