import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kldiv_isinf_kernel(input_ptr, target_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    inp = tl.load(input_ptr + offs, mask=mask, other=0.0)
    tgt = tl.load(target_ptr + offs, mask=mask, other=0.0)
    # KLDivLoss(reduction="none"): target * (log(target) - input)
    loss = tgt * (tl.log(tgt) - inp)
    result = tl.isinf(loss)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        out = torch.empty_like(input)
        n_elements = input.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _kldiv_isinf_kernel[grid](input, target, out, n_elements, BLOCK=BLOCK)
        return out
