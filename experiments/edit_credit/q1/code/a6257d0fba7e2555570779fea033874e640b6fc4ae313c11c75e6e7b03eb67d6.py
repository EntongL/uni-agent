import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, w_ptr, out_ptr, multiplier, numel,
                     H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, numel, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask)
        # Broadcast parameter of shape (H, W) against x of shape (B, H, W).
        wcol = offs % W
        wrow = (offs // W) % H
        w_offs = wrow * W + wcol
        w = tl.load(w_ptr + w_offs, mask=mask)
        y = tl.math.ceil(x) * w * multiplier
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier
        self.input_tensor = torch.nn.Parameter(torch.randn(input_size))

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        H, W = self.input_tensor.shape[-2], self.input_tensor.shape[-1]
        BLOCK = 1024
        grid = (256,)
        _ceil_mul_kernel[grid](
            x,
            self.input_tensor,
            out,
            self.multiplier,
            numel,
            H,
            W,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
