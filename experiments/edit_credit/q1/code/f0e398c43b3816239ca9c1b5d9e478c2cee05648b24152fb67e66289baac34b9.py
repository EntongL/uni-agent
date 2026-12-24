import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_square_kernel(x, out,
                               batch_size, num_classes,
                               BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    row_base = x + row * num_classes

    # Find the max over the row
    m = float('-inf')
    for start in range(0, num_classes, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < num_classes
        vals = tl.load(row_base + cols, mask=mask)
        m = tl.maximum(m, tl.max(tl.where(mask, vals, float('-inf'))))

    # Sum of exp(x - max)
    l = 0.0
    for start in range(0, num_classes, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < num_classes
        vals = tl.load(row_base + cols, mask=mask)
        l += tl.sum(tl.where(mask, tl.exp(vals - m), 0.0))

    log_sum_exp = m + tl.log(l)

    # Compute log_softmax and square
    for start in range(0, num_classes, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < num_classes
        vals = tl.load(row_base + cols, mask=mask)
        ls = vals - log_sum_exp
        tl.store(out + row * num_classes + cols, ls * ls, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, num_classes = x.shape
        out = torch.empty_like(x)
        _log_softmax_square_kernel[(batch_size,)](
            x, out, batch_size, num_classes,
            BLOCK_SIZE=triton.next_power_of_2(num_classes),
        )
        return out
