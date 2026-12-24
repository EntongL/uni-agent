import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(xp, yp, sbuf, outp, cntp, n,
                      NPROG: tl.constexpr, NCHUNK: tl.constexpr, BLOCK: tl.constexpr):
    """Single fused kernel computing torch.sinc(torch.dist(x, y)).

    The flattened (row-major) vectors are split into NCHUNK equal contiguous
    chunks.  A fixed grid of NPROG programs is launched; program p handles the
    chunk with index p % NCHUNK.  Each program loads its whole chunk into
    registers, tiles it, computes sum((x - y)^2) and atomically adds the
    partial into sbuf.  A standard atomic spin-wait (tl.atomic_add /
    tl.atomic_cas) synchronizes the grid once every program has recorded its
    contribution; program 0 then reads the fully-reduced sum, takes the square
    root (L2 distance) and evaluates the normalized sinc  sin(pi*d)/(pi*d)
    into out.
    """
    pid = tl.program_id(0)

    chunk_start = (pid % NCHUNK) * (n // NCHUNK)
    cend = chunk_start + (n // NCHUNK)
    offs = tl.arange(0, BLOCK)
    ssum = tl.zeros((BLOCK,), dtype=tl.float32)
    j = 0
    while j < BLOCK:
        pos = chunk_start + j + offs
        m = pos < cend
        xv = tl.load(xp + pos, mask=m)
        yv = tl.load(yp + pos, mask=m)
        d = xv - yv
        ssum += d * d
        j += BLOCK
    tl.atomic_add(sbuf, tl.sum(ssum, 0))

    # grid-wide barrier: wait until all NPROG programs have recorded their
    # partial sums (each program contributes exactly one arrival).
    done = tl.atomic_add(cntp, 1)
    while done < NPROG:
        done = tl.atomic_cas(cntp, done, done)

    if pid == 0:
        s = tl.load(sbuf)
        dist = tl.sqrt(s)
        pi = 3.14159265358979323846
        th = pi * dist
        sn = tl.sin(th)
        val = tl.where(th == 0.0, 1.0, sn / th)
        tl.store(outp, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()

        NPROG = 16
        NCHUNK = 16
        BLOCK = 512

        buf = torch.empty(4, dtype=torch.float32, device=x.device)
        buf[0] = 0.0
        buf[1] = 0.0
        sbuf = buf[0:1]
        cntp = buf[1:2]
        out = buf[2:3]

        _dist_sinc_kernel[(NPROG,)](x, y, sbuf, out, cntp, n,
                                    NPROG=NPROG, NCHUNK=NCHUNK, BLOCK=BLOCK)
        return out.reshape(())
