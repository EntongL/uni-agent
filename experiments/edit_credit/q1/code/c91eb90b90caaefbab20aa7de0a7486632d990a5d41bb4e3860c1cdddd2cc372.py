import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(a_ptr, b_ptr, equal_ptr, log2_a_ptr, log2_b_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0)
    b = tl.load(b_ptr + offs, mask=mask, other=0)
    tl.store(equal_ptr + offs, (a == b).to(tl.int8), mask=mask)
    tl.store(log2_a_ptr + offs, tl.log2(a.to(tl.float32)), mask=mask)
    tl.store(log2_b_ptr + offs, tl.log2(b.to(tl.float32)), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, a, b):
        a = a.contiguous()
        b = b.contiguous()
        n = a.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)

        equal = torch.empty((n,), dtype=torch.int8, device=a.device)
        log2_a = torch.empty((n,), dtype=torch.float32, device=a.device)
        log2_b = torch.empty((n,), dtype=torch.float32, device=a.device)

        _fused_kernel[grid](a, b, equal, log2_a, log2_b, n, BLOCK=BLOCK)

        return equal, log2_a, log2_b
