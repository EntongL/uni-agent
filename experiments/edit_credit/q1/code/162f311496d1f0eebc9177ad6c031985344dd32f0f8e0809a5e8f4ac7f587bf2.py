import torch
import torch.nn as nn
import triton
import triton.language as tl


_E_BLOCK = 32


@triton.jit
def _isin_and_kernel(
    XB,   # contiguous int32 flat view of x bits [M*N]
    EB,   # contiguous int32 flat view of elements bits [E]
    Out,  # int8 flat [M*N]
    E,
    E_BLOCK: tl.constexpr,
):
    p0 = tl.program_id(0)
    base = p0 * 32
    off = tl.arange(0, 32)
    xb = tl.load(XB + base + off)

    isin = tl.zeros((32,), dtype=tl.int1)
    for es in tl.range(0, E, E_BLOCK):
        eb = tl.arange(0, E_BLOCK)
        eidx = es + eb
        m = eidx < E
        ev = tl.load(EB + eidx, mask=m, other=0)
        hit = tl.max(xb[:, None] == ev[None, :], 1)
        isin = isin | hit

    x1 = (xb == 1065353216)
    out = (isin & x1).to(tl.int8)
    tl.store(Out + base + off, out)


class ModelNew(nn.Module):
    def __init__(self, input_shape, elements_shape):
        super().__init__()
        self.elements = nn.Parameter(torch.randn(elements_shape))

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        E = self.elements.numel()
        dev = x.device

        xb = x.view(torch.int32).view(-1)
        eb = self.elements.view(torch.int32).view(-1)

        out8 = torch.empty(M * N, device=dev, dtype=torch.int8)

        nprogs = triton.cdiv(M * N, 32)
        _isin_and_kernel[(nprogs,)](
            xb, eb, out8,
            E,
            E_BLOCK=_E_BLOCK,
        )
        return out8.view(torch.bool).reshape(M, N)
