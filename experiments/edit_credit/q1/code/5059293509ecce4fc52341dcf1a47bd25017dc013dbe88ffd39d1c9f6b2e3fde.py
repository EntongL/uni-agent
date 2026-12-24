import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_mul_kernel(x_ptr, w_ptr, out_ptr, multiplier, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        y = tl.ceil(x) * w * multiplier
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier
        self.input_tensor = torch.nn.Parameter(torch.randn(input_size))

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[0]
        x = x.contiguous()
        w = self.input_tensor.to(device=x.device, dtype=x.dtype).contiguous()
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        n_elements = int(x.numel())
        multiplier = float(self.multiplier)
        BLOCK = 128
        grid = (256,)
        _ceil_mul_kernel[grid](
            x,
            w,
            out,
            multiplier,
            n_elements,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
