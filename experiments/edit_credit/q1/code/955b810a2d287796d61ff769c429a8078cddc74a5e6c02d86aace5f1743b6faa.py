import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    b = x.to(tl.int32, bitcast=True)
    isinf = (b == 0x7F800000) | (b == 0xFF800000)
    tl.store(out_ptr + offs, isinf, mask=m)


class ModelNew(nn.Module):
    def forward(self, x):
        xd = x.detach()
        numel = xd.numel()
        out = torch.empty(xd.shape, dtype=torch.bool, device=xd.device)
        if numel == 0:
            return out
        xf = xd.reshape(-1)
        of = out.reshape(-1)
        _isinf_kernel[(triton.cdiv(numel, 1024),)](xf, of, numel, BLOCK_SIZE=1024)
        return of.reshape(xd.shape)
