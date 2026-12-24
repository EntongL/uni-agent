import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_one_hot_kernel(x_ptr, out_ptr, batch_size, num_classes, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < num_classes
    vals = tl.load(x_ptr + row * num_classes + offs, mask=mask, other=float('-inf'))
    vals = tl.log(1.0 + vals)
    # Tie-break toward the lowest index to match torch.argmax (first max):
    # give index 0 the largest bonus so among equal values the smallest index wins.
    vals = vals + ((BLOCK_C - 1 - offs).to(tl.float32)) * 1e-6
    argmax = tl.argmax(vals, axis=0)
    out = (offs == argmax).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * num_classes + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, num_classes = x.shape
        out = torch.empty_like(x)
        BLOCK_C = max(16, triton.next_power_of_2(num_classes))
        _log1p_one_hot_kernel[(batch_size,)](
            x, out, batch_size, num_classes, BLOCK_C=BLOCK_C
        )
        return out
