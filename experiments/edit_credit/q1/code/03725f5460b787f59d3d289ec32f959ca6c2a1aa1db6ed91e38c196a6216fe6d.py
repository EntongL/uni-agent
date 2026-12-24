import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kl_kernel(X, Target, OUT, num_rows, num_cols, BLOCK: tl.constexpr):
    # single program reduces the whole tensor
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in range(num_rows):
        cols = tl.arange(0, BLOCK)
        mask = cols < num_cols
        x = tl.load(X + row * num_cols + cols, mask=mask, other=0.0)
        t = tl.load(Target + row * num_cols + cols, mask=mask, other=0.0)
        p = tl.sigmoid(x)
        term = t * (tl.log(t) - p)
        term = tl.where(mask, term, 0.0)
        acc += term
    total = tl.sum(acc, axis=0)
    tl.store(OUT, total / (num_rows * num_cols))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, target):
        x = x.contiguous()
        target = target.contiguous()
        num_rows, num_cols = x.shape
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(num_cols)
        _sigmoid_kl_kernel[(1,)](
            x, target, out, num_rows, num_cols, BLOCK=BLOCK,
        )
        return out
