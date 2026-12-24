import torch
import triton
import triton.language as tl


@triton.jit
def _neg_logical_not_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # logical_not(neg(x)): neg preserves zero-ness, so this is (x != 0)
        y = (x != 0).to(tl.int8)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _neg_logical_not_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
