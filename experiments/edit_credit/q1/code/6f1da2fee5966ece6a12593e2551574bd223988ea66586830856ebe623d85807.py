import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    input_size,
    N: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    offs = tl.arange(0, N)
    mask = offs < input_size
    x = tl.load(x_ptr + row * input_size + offs, mask=mask, other=float("-inf"))

    # Exact 20-term summation (N == input_size, no padding) for accuracy.
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    se = tl.sum(e, axis=0)
    p = e / se                      # softmax probabilities, sum == 1
    # log(p) via log1p of a positive ratio: avoids subtracting near-equal floats.
    log_softmax = tl.log1p(p - 1.0)

    # tanh(log p) = 1 - 2 / (e^{2 log p} + 1) = 1 - 2 / (p^2 + 1)  (monotonic)
    p2 = p * p
    result = 1.0 - 2.0 / (p2 + 1.0)

    tl.store(out_ptr + row * input_size + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        orig_shape = x.shape
        x = x.reshape(-1, self.input_size)
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        grid = (n_rows,)
        _logsoftmax_tanh_kernel[grid](
            x,
            out,
            n_rows,
            self.input_size,
            N=self.input_size,
            num_warps=4,
        )
        return out.reshape(orig_shape)
