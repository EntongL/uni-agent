import torch
import triton
import triton.language as tl


@triton.jit
def _eq_mask_flat_kernel(x_ptr, y_ptr, out_ptr, total, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    valid = offs < total
    xv = tl.load(x_ptr + offs, mask=valid, other=0.0)
    yv = tl.load(y_ptr + offs, mask=valid, other=0.0)
    res = tl.where(xv == yv, 1.0, 0.0)
    tl.store(out_ptr + offs, res, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super(ModelNew, self).__init__()
        self.threshold = threshold

    def forward(self, x, y):
        x2 = x.contiguous()
        y2 = y.contiguous()
        total = x2.numel()
        out = torch.empty((total,), dtype=torch.float32, device=x2.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _eq_mask_flat_kernel[grid](x2, y2, out, total, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(x2.shape)
