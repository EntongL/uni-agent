import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logical_not_softplus_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    total = tl.cdiv(n_elements, BLOCK)
    for i in range(pid, total, num_progs):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        result = (1.0 - x.to(tl.float32))
        softplus = tl.log(1.0 + tl.exp(result))
        tl.store(out_ptr + offs, softplus, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        n_elements = x.numel()
        grid = (256,)
        _logical_not_softplus_kernel[grid](x, out, n_elements, BLOCK=1024)
        return out
