import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_store_kernel(distp, outp):
    dist = tl.load(distp)
    px = 3.14159265358979323846264338327950288419716939937510582097494459230 * dist
    val = tl.sin(px) / px
    val = tl.where(dist == 0, 1.0, val)
    tl.store(outp, val)


@triton.jit
def _dist_partial_kernel(xp, yp, outp, n_per, block_start, BLOCK_SIZE: tl.constexpr):
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_per
    xv = tl.load(xp + offs, mask=mask)
    yv = tl.load(yp + offs, mask=mask)
    d = xv - yv
    s = tl.sum(d * d)
    tl.store(outp, s)


@triton.jit
def _dist_full_kernel(xp, yp, outp, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(xp + offs, mask=mask)
    yv = tl.load(yp + offs, mask=mask)
    d = xv - yv
    s = tl.sum(d * d)
    tl.store(outp, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        dev = x.device

        dist_sq = torch.empty((), device=dev, dtype=torch.float32)
        result = torch.empty((), device=dev, dtype=torch.float32)

        if N <= 65536:
            BS = triton.next_power_of_2(max(N, 1))
            _dist_full_kernel[(1,)](x, y, dist_sq, N, BLOCK_SIZE=BS)
        else:
            nprog = 256
            n_per = triton.cdiv(N, nprog)
            pbs = triton.next_power_of_2(max(n_per, 1))
            part = torch.empty(nprog, device=dev, dtype=torch.float32)
            _dist_partial_kernel[(nprog,)](x, y, part, n_per, 0, BLOCK_SIZE=pbs)
            dist_sq = torch.sum(part)

        _sinc_store_kernel[(1,)](dist_sq, result)
        return result
