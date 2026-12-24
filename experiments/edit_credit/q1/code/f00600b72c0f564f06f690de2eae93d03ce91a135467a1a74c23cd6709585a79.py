import torch
import triton
import triton.language as tl


@triton.jit
def _stack_kernel(x1_ptr, x2_ptr, out_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = tl.cdiv(n_elem, BLOCK)
    for start in range(pid * BLOCK, total * BLOCK, num * BLOCK):
        offs = start * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        a = tl.load(x1_ptr + offs, mask=mask)
        b = tl.load(x2_ptr + offs, mask=mask)
        # out shape (2, N): out[0] = x1, out[1] = x2
        tl.store(out_ptr + offs, a, mask=mask)
        tl.store(out_ptr + n_elem + offs, b, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n_elem = x1.numel()
        out = torch.empty((2,) + tuple(x1.shape), device=x1.device, dtype=x1.dtype)
        BLOCK = 1024
        grid = (256,)
        _stack_kernel[grid](x1, x2, out, n_elem, BLOCK=BLOCK, num_warps=4)
        return out
