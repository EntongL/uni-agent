import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_floor_kernel(X1_ptr, T1_ptr, X2_ptr, OUT_ptr,
                              ELEMENTS,
                              BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < ELEMENTS

    x1 = tl.load(X1_ptr + offsets, mask=mask)
    t1 = tl.load(T1_ptr + offsets, mask=mask)
    x2 = tl.load(X2_ptr + offsets, mask=mask)

    y1 = (x1 != 0) & (t1 != 0)
    y2_floored = tl.floor(x2)
    res = y1 & (y2_floored != 0)

    tl.store(OUT_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(*shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(*shape2))

    def forward(self, x1, x2):
        orig_shape = x1.shape
        ELEMENTS = x1.numel()

        x1_f = x1.reshape(-1)
        t1_f = self.tensor1.reshape(-1)
        x2_f = x2.reshape(-1)

        OUT_f = torch.empty(ELEMENTS, dtype=torch.bool, device=x1.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(ELEMENTS, BLOCK_SIZE),)

        _logical_and_floor_kernel[grid](
            x1_f, t1_f, x2_f, OUT_f,
            ELEMENTS,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return OUT_f.reshape(orig_shape)
