import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_one_hot_kernel(x_ptr, out_ptr, num_classes, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < num_classes
    vals = tl.load(x_ptr + row * num_classes + offs, mask=mask, other=float('-inf'))
    # torch.log1p is monotonic, so argmax(log1p(x)) == argmax(x).
    # Computing argmax directly on x avoids any tl.log inaccuracy and is bit-exact.
    argmax = tl.argmax(vals, axis=0)
    result = (offs == argmax).to(tl.float32)
    tl.store(out_ptr + row * num_classes + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        num_classes = x.size(1)
        BLOCK_C = triton.next_power_of_2(num_classes)
        _log1p_one_hot_kernel[(x.size(0),)](x, out, num_classes, BLOCK_C=BLOCK_C)
        return out
