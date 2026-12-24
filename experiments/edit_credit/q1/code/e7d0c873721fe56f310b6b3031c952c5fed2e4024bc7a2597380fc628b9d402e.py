import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr, ITERS: tl.constexpr):
    # Repaired Triton kernel for reference: result = torch.sinc(torch.dist(x, y))
    #   torch.dist(x, y)  = sqrt(sum_i (x_i - y_i)^2)          (Euclidean L2 distance)
    #   torch.sinc(d)     = sin(pi * d) / (pi * d), sinc(0) = 1
    #
    # Every value in the reduction stays in fp32 so the loop-carried accumulator
    # `acc` keeps a single consistent type (fixes the fp16-init vs fp32-reassign
    # CompilationError) and so the ~8192 squared differences do not overflow the
    # fp16 range. Only the final scalar is written.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for i in tl.range(0, ITERS):
        base = (pid * ITERS + i) * BLOCK_SIZE
        m = base + offs < N
        xv = tl.load(X + base + offs, mask=m).to(tl.float32)
        yv = tl.load(Y + base + offs, mask=m).to(tl.float32)
        diff = xv - yv
        sq = tl.where(m, diff * diff, 0.0)
        acc = acc + sq

    # Reduce each program's partial sum of squared differences.
    partial = tl.sum(acc)

    # Combine partials across all programs (grid <= 65535 so this fits one block).
    G = tl.num_programs(0)
    if G > 1:
        bar = tl.program_id(0) * BLOCK_SIZE
        slot = tl.arange(0, BLOCK_SIZE)
        tl.store(OUT + bar + slot, tl.where(slot < G, partial, 0.0))
        tl.debug_barrier()
        offs2 = tl.arange(0, G)
        pvals = tl.load(OUT + offs2 * BLOCK_SIZE, mask=offs2 < G, other=0.0)
        partial = tl.sum(pvals)

    dist = tl.sqrt(partial)
    pi = 3.141592653589793
    # sinc(0) = 1 exactly; otherwise sin(pi*d)/(pi*d).
    s = tl.where(dist == 0.0, 1.0, tl.sin(pi * dist) / (pi * dist))
    if pid == 0:
        tl.store(OUT, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        dev = x.device
        # fp32 workspace doubles as the reduction scratch (first grid*BLOCK elements)
        # and, after the kernel, as the single-element scalar output.
        N = x.numel()
        BLOCK_SIZE = 256
        GP = min(16, triton.cdiv(N, BLOCK_SIZE))
        ITERS = triton.cdiv(N, GP * BLOCK_SIZE)
        out = torch.empty(GP * BLOCK_SIZE, device=dev, dtype=torch.float32)
        _dist_sinc_kernel[(GP,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE, ITERS=ITERS)
        return out[:1]
