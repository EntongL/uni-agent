import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(x_ptr, out_ptr, batch, hw, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    prog_id = tl.program_id(0)
    for hw_start in range(prog_id * BLOCK, hw, num_progs * BLOCK):
        offs = hw_start + tl.arange(0, BLOCK)
        mask = offs < hw
        for i in range(batch):
            base = i * 3 * hw
            v0 = tl.load(x_ptr + base + offs, mask=mask)
            v1 = tl.load(x_ptr + base + hw + offs, mask=mask)
            v2 = tl.load(x_ptr + base + 2 * hw + offs, mask=mask)
            mean = (v0 + v1 + v2) / 3.0
            d0 = v0 - mean
            d1 = v1 - mean
            d2 = v2 - mean
            sq = d0 * d0 + d1 * d1 + d2 * d2
            std = tl.sqrt(sq / 2.0)
            tl.store(out_ptr + base + offs, std + std * v0, mask=mask)
            tl.store(out_ptr + base + hw + offs, std + std * v1, mask=mask)
            tl.store(out_ptr + base + 2 * hw + offs, std + std * v2, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        hw = x.shape[2] * x.shape[3]
        out = torch.empty_like(x)
        grid = (256,)
        _std_addcmul_kernel[grid](x, out, batch, hw, 256)
        return out
