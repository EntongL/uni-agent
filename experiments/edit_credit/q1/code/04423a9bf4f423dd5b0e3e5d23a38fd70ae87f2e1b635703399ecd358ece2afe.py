import torch
import triton
import triton.language as tl


# torch.dist(x, y) is the L2 norm over all flattened elements (fp32); the
# reference then applies torch.sinc(d) = sin(pi*d)/(pi*d) in fp32.  This
# kernel computes the whole thing on-device in a single program (grid=(1,))
# using only core Triton ops: no libdevice, no tl.constexpr, no scalar
# division (the last thing the previous candidate emitted before crashing).
@triton.jit
def _dist_sinc_kernel(X, Y, Out, n_elem, BLOCK_SIZE: tl.constexpr):
    # 1) sum of (x - y)^2 over every element, fp32.
    ssq = tl.zeros((BLOCK_SIZE,), tl.float32)
    for start in range(0, n_elem, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        m = offs < n_elem
        xv = tl.load(X + offs, mask=m, other=0.0)
        yv = tl.load(Y + offs, mask=m, other=0.0)
        d = xv - yv
        ssq += d * d
    dist = tl.sqrt(tl.sum(ssq))

    # 2) sinc(dist) = sin(pi*dist) / (pi*dist), with sinc(0) = 1.
    #    Keep pi*dist as a 1-elem tensor all the way to the store so the
    #    division stays a vector op and we never emit a scalar / None node.
    pi = 3.141592653589793
    t = tl.full((1,), dist, tl.float32)
    arg = pi * t
    num = tl.sin(arg)
    den = tl.where(t == 0.0, 1.0, arg)
    res = num / den
    tl.store(Out, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        n_elem = x.numel()
        BLOCK_SIZE = 1024
        _dist_sinc_kernel[(1,)](x, y, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    ref = torch.sinc(torch.dist(x, y))
    m = ModelNew()
    got = m(x, y)
    print("ref", ref.item(), "got", got.item())
    print("max abs diff", (ref - got).abs().max().item())
