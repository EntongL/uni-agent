import torch
import triton
import triton.language as tl


@triton.jit
def _stack_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    num_elements,
    BLOCK: tl.constexpr,
):
    # out shape: [2, *x1.shape]
    # out[0, :] = x1, out[1, :] = x2
    pid = tl.program_id(0)
    # fixed grid of 256 programs, loop tiles with num_programs
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, num_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < num_elements
        v1 = tl.load(x1_ptr + offs, mask=mask)
        v2 = tl.load(x2_ptr + offs, mask=mask)
        # write into first half (out[0]) and second half (out[1])
        tl.store(out_ptr + offs, v1, mask=mask)
        tl.store(out_ptr + num_elements + offs, v2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x1, x2):
        shape = x1.shape
        num_elements = x1.numel()
        out = torch.empty((2,) + shape, dtype=x1.dtype, device=x1.device)
        BLOCK = 1024
        grid = (256,)
        _stack_kernel[grid](
            x1,
            x2,
            out,
            num_elements,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
