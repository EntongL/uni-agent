import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_pow_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * n_cols + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    # logsumexp
    exp = tl.exp(x - x_max)
    lse = x_max + tl.log(tl.sum(exp, axis=0))
    log_softmax = x - lse
    result = log_softmax * log_softmax
    tl.store(out_ptr + row * n_cols + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(n_cols)
        _logsoftmax_pow_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out
