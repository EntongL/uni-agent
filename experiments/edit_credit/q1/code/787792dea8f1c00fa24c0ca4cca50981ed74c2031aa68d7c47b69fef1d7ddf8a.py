import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_floor_kernel(
    x1_ptr, t1_ptr, x2_ptr, out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x1 = tl.load(x1_ptr + offsets, mask=mask)
    t1 = tl.load(t1_ptr + offsets, mask=mask)
    x2 = tl.load(x2_ptr + offsets, mask=mask)

    # y1 = logical_and(x1, t1): both non-zero
    y1 = (x1 != 0) & (t1 != 0)
    # y2 = floor(x2)
    y2 = tl.floor(x2)
    # result = logical_and(y1, y2): y1 is True AND y2 != 0
    res = y1 & (y2 != 0)

    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(*shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(*shape2))

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        t1 = self.tensor1.contiguous()

        out_shape = x1.shape
        out = torch.empty(out_shape, dtype=torch.bool, device=x1.device)
        n_elements = out.numel()

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _logical_and_floor_kernel[grid](
            x1, t1, x2, out,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
