import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr, ITERS: tl.constexpr):
    # Triton reduction for reference: result = torch.sinc(torch.dist(x, y))
    #   torch.dist(x, y) = sqrt(sum_i (x_i - y_i)^2)
    #   torch.sinc(d)    = sin(pi * d) / (pi * d), sinc(0) = 1
    # The loop-carried accumulator is kept in fp32 (single consistent type) and
    # squared differences are masked with 0.0 so out-of-range lanes contribute 0.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for i in tl.range(0, ITERS):
        base = (pid * ITERS + i) * BLOCK_SIZE
        m = base + offs < N
        xv = tl.load(X + base + offs, mask=m).to(tl.float32)
        yv = tl.load(Y + base + offs, mask=m).to(tl.float32)
        diff = xv - yv
        acc = acc + tl.where(m, diff * diff, 0.0)
    ssum = tl.sum(acc)
    dist = tl.sqrt(ssum)
    pi = 3.141592653589793
    s = tl.where(dist == 0.0, 1.0, tl.sin(pi * dist) / (pi * dist))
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
        buf = torch.empty(GP, device=dev, dtype=torch.float32)
        _dist_sinc_kernel[(GP,)](x, y, buf, N, BLOCK_SIZE=BLOCK_SIZE, ITERS=ITERS)
        return buf[0:1]
