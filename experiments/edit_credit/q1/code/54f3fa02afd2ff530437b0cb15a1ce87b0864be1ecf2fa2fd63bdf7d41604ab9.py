import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, w_ptr, out_ptr, multiplier, numel, wnumel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask)
        widx = idx % wnumel
        w = tl.load(w_ptr + widx, mask=mask)
        res = tl.ceil(x) * w * multiplier
        tl.store(out_ptr + idx, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier
        self.input_tensor = torch.nn.Parameter(torch.randn(input_size))

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        wnumel = self.input_tensor.numel()
        BLOCK = 1024
        grid = (256,)
        _ceil_mul_kernel[grid](
            x, self.input_tensor, out, self.multiplier, numel, wnumel,
            BLOCK=BLOCK,
        )
        return out
