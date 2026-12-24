import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_eq_kernel(x_ptr, out_ptr, threshold, n_elements,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, n_programs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        res = (sp == threshold).to(tl.int8)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        grid = (256,)
        _softplus_eq_kernel[grid](
            x, out, self.threshold, n, BLOCK=1024,
            num_warps=4,
        )
        return out
