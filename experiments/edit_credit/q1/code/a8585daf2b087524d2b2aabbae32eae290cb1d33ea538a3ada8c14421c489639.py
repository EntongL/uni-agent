import torch
import triton
import triton.language as tl


@triton.jit
def _relu_count_nonzero_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    relu_x = tl.maximum(x, 0.0)
    count = tl.sum(tl.where(relu_x != 0.0, 1.0, 0.0).to(tl.int32))
    tl.store(out_ptr, count)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((), device=x.device, dtype=torch.int32)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (1,)
        _relu_count_nonzero_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
