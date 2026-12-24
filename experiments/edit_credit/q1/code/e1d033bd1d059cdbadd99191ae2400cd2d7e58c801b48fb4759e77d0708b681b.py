import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(x_ptr, out_ptr,
                    num_rows, num_classes,
                    BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * num_classes
    x = tl.load(x_ptr + base + tl.arange(0, BLOCK))
    mx = tl.max(x, axis=0)
    # first (lowest-index) occurrence of the max
    mask = x == mx
    idx = tl.argmax(mask, axis=0)
    out = tl.zeros((BLOCK,), dtype=x.dtype)
    out = tl.where(tl.arange(0, BLOCK) == idx, 1.0, 0.0)
    tl.store(out_ptr + base + tl.arange(0, BLOCK), out)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x):
        num_classes = self.num_classes
        x = x.contiguous()
        num_rows = x.shape[0]
        out = torch.empty_like(x)
        _one_hot_kernel[(num_rows,)](
            x, out,
            num_rows, num_classes,
            BLOCK=triton.next_power_of_2(num_classes),
        )
        return out
