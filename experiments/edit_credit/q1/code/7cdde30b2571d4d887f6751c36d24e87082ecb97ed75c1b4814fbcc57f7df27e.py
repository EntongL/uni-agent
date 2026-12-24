import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(x_ptr, y_ptr, out_min_ptr, out_or_ptr,
                    N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    out_min = tl.minimum(x, y)
    bx = (x > 0.5).to(tl.int32)
    by = (y > 0.5).to(tl.int32)
    out_or = ((bx + by) > 0).to(tl.int1)
    tl.store(out_min_ptr + offs, out_min, mask=mask)
    tl.store(out_or_ptr + offs, out_or, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        x = input1.contiguous()
        y = input2.contiguous()
        shape = x.shape
        N = x.numel()
        out_min = torch.empty_like(x)
        out_or = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _min_or_kernel[grid](x, y, out_min, out_or, N, BLOCK_SIZE=BLOCK_SIZE)
        return out_min, out_or
