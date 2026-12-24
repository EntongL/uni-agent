import torch
import triton
import triton.language as tl


@triton.jit
def _stack_copy_kernel(
    src1_ptr,
    src2_ptr,
    dst_ptr,
    n_elements,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * TILE, n_elements, num * TILE):
        offs = base + tl.arange(0, TILE)
        mask = offs < n_elements
        a = tl.load(src1_ptr + offs, mask=mask)
        b = tl.load(src2_ptr + offs, mask=mask)
        # output shape (2, ...): out[0] = x1, out[1] = x2
        tl.store(dst_ptr + offs, a, mask=mask)
        tl.store(dst_ptr + n_elements + offs, b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x1, x2):
        shape = x1.shape
        n_elements = x1.numel()
        out = torch.empty((2,) + shape, dtype=x1.dtype, device=x1.device)
        TILE = 1024
        grid = (256,)
        _stack_copy_kernel[grid](
            x1,
            x2,
            out,
            n_elements,
            TILE=TILE,
        )
        return out
