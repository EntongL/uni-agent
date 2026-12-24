import torch
import triton
import triton.language as tl


@triton.jit
def _log2_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float32)
    tl.store(out_ptr + offs, tl.log2(x), mask=mask)


@triton.jit
def _equal_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0)
    b = tl.load(b_ptr + offs, mask=mask, other=0)
    tl.store(out_ptr + offs, (a == b).to(tl.int8), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, a, b):
        a = a.contiguous()
        b = b.contiguous()
        n = a.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)

        log2_a = torch.empty((n,), dtype=torch.float32, device=a.device)
        log2_b = torch.empty((n,), dtype=torch.float32, device=a.device)
        equal = torch.empty((n,), dtype=torch.int8, device=a.device)

        _log2_kernel[grid](a, log2_a, n, BLOCK=BLOCK)
        _log2_kernel[grid](b, log2_b, n, BLOCK=BLOCK)
        _equal_kernel[grid](a, b, equal, n, BLOCK=BLOCK)

        return equal, log2_a, log2_b
