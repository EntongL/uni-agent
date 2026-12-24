import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, p_ptr, out_ptr, multiplier, numel, pnumel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, numel, nprog * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        # input_tensor is (H, W) and broadcasts over the leading batch dims of x.
        # Flattened, its stride is pnumel, so element idx maps to idx % pnumel.
        p = tl.load(p_ptr + (idx % pnumel), mask=mask, other=0.0)
        out = tl.ceil(x) * p * multiplier
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier
        self.input_tensor = torch.nn.Parameter(torch.randn(input_size))

    def forward(self, x):
        x = x.contiguous()
        p = self.input_tensor.contiguous()
        numel = x.numel()
        pnumel = p.numel()
        out = torch.empty_like(x)
        BLOCK = 256
        grid = (256,)
        _ceil_mul_kernel[grid](x, p, out, self.multiplier, numel, pnumel, BLOCK=BLOCK)
        return out
