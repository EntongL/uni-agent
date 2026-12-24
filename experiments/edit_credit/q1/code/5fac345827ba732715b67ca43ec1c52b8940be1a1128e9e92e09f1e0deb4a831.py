import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_eq_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        # softplus(x) = log(1 + exp(x)), numerically stable form
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        result = (sp == threshold).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _softplus_eq_kernel[grid](
            x,
            out,
            self.threshold,
            n_elements,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
