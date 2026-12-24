import torch
import triton
import triton.language as tl


@triton.jit
def _stack_kernel(
    out_ptr,
    x1_ptr,
    x2_ptr,
    N,
    BLOCK: tl.constexpr,
):
    # out has shape [2, *xshape]; x1, x2 have shape xshape.
    # We lay out the output so that out[0, ...] == x1 and out[1, ...] == x2.
    # The total number of elements in each input is N (product of xshape).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v1 = tl.load(x1_ptr + offs, mask=mask)
    v2 = tl.load(x2_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, v1, mask=mask)
    tl.store(out_ptr + N + offs, v2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        shape = x1.shape
        N = 1
        for d in shape:
            N *= d
        out = torch.empty((2,) + shape, device=x1.device, dtype=x1.dtype)
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _stack_kernel[grid](
            out,
            x1,
            x2,
            N,
            BLOCK=BLOCK,
        )
        return out
