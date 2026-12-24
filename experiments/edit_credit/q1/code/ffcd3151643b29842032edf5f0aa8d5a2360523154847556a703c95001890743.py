import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_softplus_kernel(x_ptr, out_ptr, n_cols, threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp) - tl.log(sum_exp)
    # softplus with threshold: log(1+exp(x)) for x < threshold, else x
    result = tl.where(log_softmax < threshold,
                      tl.log(1.0 + tl.exp(log_softmax)),
                      log_softmax)
    tl.store(out_ptr + row * n_cols + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = x.shape[1]
        BLOCK = triton.next_power_of_2(n_cols)
        _log_softmax_softplus_kernel[(x.shape[0],)](
            x, out, n_cols, self.reduction_ratio, BLOCK=BLOCK
        )
        return out
