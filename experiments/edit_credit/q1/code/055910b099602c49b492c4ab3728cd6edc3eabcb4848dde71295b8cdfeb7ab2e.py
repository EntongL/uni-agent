import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_kernel(X, OUT,
                        B, F,
                        N, BLOCK_SIZE: tl.constexpr):
    """Reference: y = torch.stack([expm1(x[i,:]) for i in range(B)]) -> (B, B, F).
    OUT[b, i, f] = expm1(X[i, f]).
    Loop a fixed grid over flat output elements n in [0, N); each program tiles
    BLOCK_SIZE elements and loops with tl.num_programs(0).
    """
    start = tl.program_id(0) * BLOCK_SIZE
    npg = tl.num_programs(0)

    LOG2E: tl.constexpr = 1.44269504088896340736
    for pos in range(start, N, BLOCK_SIZE * npg):
        offs = pos + tl.arange(0, BLOCK_SIZE)
        m = offs < N

        b = offs // (B * F)
        rem = offs % (B * F)
        i = rem // F
        f = rem % F

        xv = tl.load(X + i * F + f, mask=m, other=0.0)

        e = tl.exp2(xv * LOG2E)
        em1 = e - 1.0
        em1 = tl.where(xv < 0, 1.0 / e - 1.0, em1)  # precise + sign guard for x < 0

        tl.store(OUT + offs, em1, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        B, F = x.shape
        N = B * B * F
        out = torch.empty((B, B, F), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 1024
        _stack_expm1_kernel[(256,)](x, out, B, F, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
