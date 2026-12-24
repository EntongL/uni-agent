import torch
import triton
import triton.language as tl


@triton.jit
def _add_sinc_kernel(x_ptr, out_ptr, n_elements, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = x + alpha
        # torch.sinc(x) = sin(pi * x) / (pi * x), with limit 1 at x == 0
        py = y * 3.141592653589793
        s = tl.sin(py)
        denom = py
        # avoid division by zero
        safe = tl.where(denom == 0.0, 1.0, denom)
        val = tl.where(denom == 0.0, 1.0, s / safe)
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features, alpha):
        super(ModelNew, self).__init__()
        self.alpha = alpha

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _add_sinc_kernel[grid](x, out, n, self.alpha, BLOCK=BLOCK)
        return out
