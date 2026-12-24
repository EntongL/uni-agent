import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, w_ptr, out_ptr, multiplier, numel, w_stride, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for off in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask)
        w = tl.load(w_ptr + idx % w_stride, mask=mask)
        y = tl.ceil(x) * w * multiplier
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier
        self.input_tensor = torch.nn.Parameter(torch.randn(input_size))

    def forward(self, x):
        w = self.input_tensor
        out = torch.empty_like(x)
        numel = x.numel()
        w_stride = w.numel()
        BLOCK = 1024
        grid = (256,)
        _ceil_mul_kernel[grid](
            x,
            w,
            out,
            self.multiplier,
            numel,
            w_stride,
            BLOCK=BLOCK,
        )
        return out
