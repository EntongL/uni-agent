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
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xd = torch.detach(x)
        n = xd.numel()
        out = torch.empty(xd.shape, dtype=torch.bool, device=xd.device)
        if n > 0:
            xf = xd.reshape(-1)
            of = out.reshape(-1)
            BS = 1024
            _isinf_kernel[(triton.cdiv(n, BS),)](xf, of, n, BLOCK_SIZE=BS)
            out = of.reshape(xd.shape)
        return out
