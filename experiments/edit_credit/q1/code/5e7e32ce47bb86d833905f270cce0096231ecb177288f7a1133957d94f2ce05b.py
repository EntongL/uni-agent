import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_eq_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # softplus(x) = log(1 + exp(x)), numerically stable
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        eq = (sp == threshold).to(tl.int8)
        tl.store(out_ptr + offs, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        n_elements = x.numel()
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _softplus_eq_kernel[grid](x, out, self.threshold, n_elements, BLOCK=BLOCK)
        return out.to(torch.bool)
