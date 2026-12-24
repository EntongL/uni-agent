import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(x_ptr, y_ptr, out1_ptr, out2_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    mn = tl.minimum(x, y)
    orr = (x > 0.5) | (y > 0.5)
    tl.store(out1_ptr + offs, mn, mask=mask)
    tl.store(out2_ptr + offs, orr, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        x = input1.contiguous()
        y = input2.contiguous()
        N = x.numel()
        out1 = torch.empty_like(x)
        out2 = torch.empty(N, device=x.device, dtype=torch.bool)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _min_or_kernel[grid](x, y, out1, out2, N, BLOCK_SIZE=BLOCK_SIZE)
        out1 = out1.view(x.shape)
        out2 = out2.view(y.shape)
        return out1, out2
