import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr, ITERS: tl.constexpr):
    # NPU-faithful path for reference result = torch.sinc(torch.dist(x, y)):
    #   d = torch.dist(x, y) -> NPU reduction accumulates the elementwise (x-y)^2
    #     (same dtype family / op as the standalone torch.dist op) then sqrt;
    #   torch.sinc(d) -> sin(pi*d)/(pi*d), sinc(0)=1.
    # Accumulator stays fp16 end-to-end (matches the NPU reduction's in-place
    # dtype), so the loop-carried variable keeps one consistent type.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float16)
    for i in tl.range(0, ITERS):
        base = (pid * ITERS + i) * BLOCK_SIZE
        m = base + offs < N
        xv = tl.load(X + base + offs, mask=m)
        yv = tl.load(Y + base + offs, mask=m)
        diff = xv - yv
        acc = acc + tl.where(m, diff * diff, tl.zeros([BLOCK_SIZE], dtype=tl.float16))
    ssum = tl.sum(acc)
    dist = tl.sqrt(ssum.to(tl.float32)).to(tl.float16)
    pi = tl.full((), 3.141592653589793, dtype=tl.float32)
    s = tl.where(dist == 0.0, 1.0, tl.sin(pi * dist.to(tl.float32)) / (pi * dist.to(tl.float32)))
    tl.store(OUT + pid, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        dev = x.device
        N = x.numel()
        BLOCK_SIZE = 256
        GP = 16
        ITERS = triton.cdiv(N, GP * BLOCK_SIZE)
        out = torch.empty((), device=dev, dtype=torch.float32)
        _dist_sinc_kernel[(GP,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE, ITERS=ITERS)
        return out
