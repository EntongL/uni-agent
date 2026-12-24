import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Fused: compute d = ||x - y||_2 over a flat 1-D vector of N elements,
    then out = sinc(d) = sin(pi*d)/(pi*d) (with the analytic limit sinc(0)=1)."""
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    step = BLOCK_SIZE
    base = 0
    while base < N:
        idx = base + offs
        m = idx < N
        xv = tl.load(x_ptr + idx, mask=m, other=0.0).to(tl.float32)
        yv = tl.load(y_ptr + idx, mask=m, other=0.0).to(tl.float32)
        d = xv - yv
        acc += d * d
        base += step
    d2 = tl.sum(acc)
    dist = tl.sqrt(d2)
    PI = 3.141592653589793
    s = PI * dist
    # sinc(d) = sin(s)/s ; analytic limit at s==0 is 1.
    sinv = tl.sin(s) / s
    sinc_val = tl.where(s == 0.0, 1.0, sinv)
    tl.store(out_ptr, sinc_val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x32 = x.contiguous().view(-1)
        y32 = y.contiguous().view(-1)
        N = x32.numel()
        BLOCK_SIZE = triton.next_power_of_2(N)
        if BLOCK_SIZE < 1024:
            BLOCK_SIZE = 1024
        if BLOCK_SIZE > 65536:
            BLOCK_SIZE = 65536
        out = torch.empty((), device=x.device, dtype=torch.float32)
        _dist_sinc_kernel[(1,)](x32, y32, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    ref = torch.sinc(torch.dist(x, y))
    cand = ModelNew()(x, y)
    print("ref  ", ref.item(), ref.shape, ref.dtype)
    print("cand ", cand.item(), cand.shape, cand.dtype)
    print("absdiff", (ref - cand).abs().item())
    # edge: identical vectors -> dist 0 -> sinc(0) = 1
    z = torch.randn(4, 4)
    print("edge ref ", torch.sinc(torch.dist(z, z)).item())
    print("edge cand", ModelNew()(z, z).item())
