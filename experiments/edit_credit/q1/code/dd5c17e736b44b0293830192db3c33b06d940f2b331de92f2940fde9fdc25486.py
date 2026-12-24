import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_mul_kernel(
    x_ptr,
    t1_ptr,
    t2_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    t1 = tl.load(t1_ptr + offs, mask=mask)
    t2 = tl.load(t2_ptr + offs, mask=mask)
    a = (t1 > 0).to(tl.int32)
    b = (t2 < 0).to(tl.int32)
    logical_or = ((a + b) > 0).to(x.dtype)
    out = x * logical_or
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = torch.nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n_elements, BLOCK),)
        _logical_or_mul_kernel[grid](
            x,
            self.tensor1,
            self.tensor2,
            out,
            n_elements,
            BLOCK=BLOCK,
        )
        return out
