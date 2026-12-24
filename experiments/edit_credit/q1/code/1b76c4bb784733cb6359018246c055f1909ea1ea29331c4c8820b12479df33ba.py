import torch
import triton
import triton.language as tl


@triton.jit
def _stack2_kernel(x1_ptr, x2_ptr, out_ptr,
                   n1, n2,
                   BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # out shape: [2, N, ...]; n1 = number of elements in x1, n2 = x2
    # each program handles a tile of BLOCK elements from the combined input
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # Determine which source each element belongs to.
    # out layout: first n1 elements -> x1, next n2 elements -> x2.
    is_x1 = offs < n1
    # For x1 elements, source index = offs.
    # For x2 elements, source index = offs - n1.
    idx1 = offs
    idx2 = offs - n1
    mask1 = is_x1 & (offs < n1 + n2)
    mask2 = (~is_x1) & (offs < n1 + n2)
    v1 = tl.load(x1_ptr + idx1, mask=mask1, other=0.0)
    v2 = tl.load(x2_ptr + idx2, mask=mask2, other=0.0)
    val = tl.where(is_x1, v1, v2)
    tl.store(out_ptr + offs, val, mask=offs < n1 + n2)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x1, x2):
        shape = list(x1.shape)
        out = torch.empty((2,) + shape, dtype=x1.dtype, device=x1.device)
        n1 = x1.numel()
        n2 = x2.numel()
        total = n1 + n2
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _stack2_kernel[grid](
            x1, x2, out,
            n1, n2,
            BLOCK=BLOCK,
        )
        return out
