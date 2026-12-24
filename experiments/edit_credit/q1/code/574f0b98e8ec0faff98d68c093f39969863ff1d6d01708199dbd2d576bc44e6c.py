import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _dist_sinc_kernel(X, Y, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float64)
    y = tl.load(Y + offs, mask=mask, other=0.0).to(tl.float64)
    diff = x - y
    sse = tl.sum(diff * diff)
    dist = tl.sqrt(sse)
    pi = tl.constexpr(3.14159265358979323846264338327950288419716939937510)
    arg = pi * dist
    num = libdevice.sinf(arg)
    den = tl.where(dist == 0.0, 1.0, arg)
    result = num / den
    tl.store(Out, result.to(tl.float32))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _dist_sinc_kernel[grid](x, y, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    ref = torch.sinc(torch.dist(x, y))
    m = ModelNew()
    got = m(x, y)
    print("ref", ref.item(), "got", got.item())
    print("max abs diff", (ref - got).abs().max().item())
