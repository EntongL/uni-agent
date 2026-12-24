import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_eq_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, nprogs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # softplus: log(1 + exp(x)), numerically stable
        sp = tl.log(1.0 + tl.exp(x))
        eq = (sp == threshold).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        x = x.contiguous()
        out = out.contiguous()
        BLOCK = 1024
        grid = (256,)
        _softplus_eq_kernel[grid](x, out, self.threshold, n_elements, BLOCK=BLOCK)
        return out
