import torch
import triton
import triton.language as tl


@triton.jit
def _stack_expm1_kernel(X, OUT, B, F, BF, N, BLOCK_SIZE: tl.constexpr):
    """Reference (exact layout):
        y = torch.stack([expm1(x_i) for i in range(B)])
      - B == 1  -> 1-D input [F];      out = stack([f0..f_{F-1}]) = [F]
      - B >  1  -> 2-D input [B, F];   out[b, f] = expm1(x[b, f]) -> [B, F]
    Emits exactly that layout.  x[b, f] flat index = b*F + f  (b = s//F, f = s%F).
    Scalar branch selects the per-row source flat index (no masked arange gather).
    """
    start = tl.program_id(0) * BLOCK_SIZE
    npg = tl.num_programs(0)

    LOG2E: tl.constexpr = 1.44269504088896340736
    for pos in range(start, N, BLOCK_SIZE * npg):
        offs = pos + tl.arange(0, BLOCK_SIZE)
        m = offs < N

        b = offs // F          # row b of x
        f = offs % F           # feature f
        sf = b * F + f         # flat index of x[b, f]

        is0 = b == 0
        src = tl.where(is0, f, sf)
        xv = tl.load(X + src, mask=m, other=0.0)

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
        F = int(x.shape[-1])
        if x.dim() == 1:
            B = 1
            out = torch.empty((F,), dtype=x.dtype, device=x.device)
            N = F
        else:
            B = int(x.shape[0])
            out = torch.empty((B, F), dtype=x.dtype, device=x.device)
            N = B * F
        BF = B * F
        _stack_expm1_kernel[(256,)](x, out, B, F, BF, N, BLOCK_SIZE=1024)
        return out
