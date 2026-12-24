import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf')).to(tl.float32)
    # Stable log-softmax computed in fp32.
    xmax = tl.max(x, axis=0)
    ex = tl.exp(x - xmax)
    s = tl.sum(ex, axis=0)
    logsumexp = xmax + tl.log(s)
    logsoftmax = x - logsumexp
    out = tl.math.tanh(logsoftmax)
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        N = shape[-1]
        rows = x.numel() // N
        x2d = x.reshape(rows, N)
        out2d = out.reshape(rows, N)
        BLOCK_N = 32
        grid = (rows,)
        _logsoftmax_tanh_kernel[grid](
            x2d, out2d, N,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
