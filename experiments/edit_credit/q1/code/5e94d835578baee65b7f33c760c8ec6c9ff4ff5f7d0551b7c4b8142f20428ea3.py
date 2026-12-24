import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(x_ptr, y_ptr, out_min_ptr, out_or_ptr, n_elements,
                    BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    mn = tl.minimum(x, y)
    orr = (x > 0.5) | (y > 0.5)
    tl.store(out_min_ptr + offs, mn, mask=mask)
    tl.store(out_or_ptr + offs, orr, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, input1, input2):
        out_min = torch.empty_like(input1)
        out_or = torch.empty_like(input1, dtype=torch.bool)

        shape = input1.shape
        numel = input1.numel()

        x = input1.reshape(-1)
        y = input2.reshape(-1)
        o1 = out_min.reshape(-1)
        o2 = out_or.reshape(-1)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _min_or_kernel[grid](x, y, o1, o2, numel, BLOCK_SIZE=BLOCK_SIZE)

        return out_min, out_or
