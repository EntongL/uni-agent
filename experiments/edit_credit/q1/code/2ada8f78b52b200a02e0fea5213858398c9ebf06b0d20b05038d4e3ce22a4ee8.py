import torch
import triton
import triton.language as tl


@triton.jit
def _min_or_kernel(a_ptr, b_ptr, out_min_ptr, out_or_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    mn = tl.minimum(a, b)
    oa = (a > 0.5)
    ob = (b > 0.5)
    orr = tl.where(oa, 1, 0) + tl.where(ob, 1, 0)
    orr = (orr > 0)
    tl.store(out_min_ptr + offs, mn, mask=mask)
    tl.store(out_or_ptr + offs, orr, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        a = input1.contiguous()
        b = input2.contiguous()
        n_elem = a.numel()
        out1 = torch.empty_like(a)
        out2 = torch.empty(a.shape, dtype=torch.bool, device=a.device)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _min_or_kernel[grid](a, b, out1, out2, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
