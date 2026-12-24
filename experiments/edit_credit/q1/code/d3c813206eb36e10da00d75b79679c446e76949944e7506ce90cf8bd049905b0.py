import torch
import triton
import triton.language as tl


@triton.jit
def _logical_and_floor_kernel(X1_PTR, T1_PTR, X2_PTR, OUT_PTR,
                              numel,
                              BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel

    x1 = tl.load(X1_PTR + offsets, mask=mask)
    t1 = tl.load(T1_PTR + offsets, mask=mask)
    x2 = tl.load(X2_PTR + offsets, mask=mask)

    # logical_and for floats: non-zero means True
    y1 = (x1 != 0) & (t1 != 0)
    y2_floored = tl.floor(x2)
    result = y1 & (y2_floored != 0)

    tl.store(OUT_PTR + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape1, shape2):
        super(ModelNew, self).__init__()
        self.tensor1 = torch.nn.Parameter(torch.randn(*shape1))
        self.tensor2 = torch.nn.Parameter(torch.randn(*shape2))

    def forward(self, x1, x2):
        numel = x1.numel()
        x1_flat = x1.contiguous().view(-1)
        t1_flat = self.tensor1.contiguous().view(-1)
        x2_flat = x2.contiguous().view(-1)

        out = torch.empty(x1.shape, dtype=torch.bool, device=x1.device)
        out_flat = out.view(-1)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _logical_and_floor_kernel[grid](x1_flat, t1_flat, x2_flat, out_flat, numel, BLOCK_SIZE=BLOCK_SIZE)

        return out
