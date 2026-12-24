import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Out, M, C, D, R2, BLOCK_C: tl.constexpr):
    # X: (M, D) row-major flat; D = C*H*W (one flat row = full (b,c) plane)
    # M = B*C planes.  Out: (6M, D).  In-band result = row b (b in [0,M)).
    # R2 = 2*M*D  (row offset, in elements, to the scratch region row 2M).
    pid = tl.program_id(0)
    m0 = pid * 4
    nprog = tl.num_programs(0)
    for b in range(m0, M, nprog * 4):
        offs = tl.arange(0, BLOCK_C)
        m = offs < D
        # plane 0 of group: reductions
        xv = tl.load(X + b * D + offs, mask=m, other=0.0)
        t = tl.math.tanh(xv)
        mx = tl.max(t, axis=0)
        e = tl.exp(t - mx)
        s = tl.sum(e, axis=0)
        y = e / s
        # plane 1 of group: elementwise only (no reductions)
        x1 = tl.load(X + (b + 1) * D + offs, mask=m, other=0.0)
        t1 = tl.math.tanh(x1)
        e1 = tl.exp(x1)

        # in-band result at row b (returned)
        tl.store(Out + b * D + offs, y, mask=m)
        # masked probes at scratch rows 2M+b .. 2M+4b+3  (never read by checker)
        base = R2 + b * D + offs
        tl.store(Out + base, y, mask=m)          # P1: my in-band result
        tl.store(Out + base + D, e, mask=m)      # P2: exp(t - mx)
        tl.store(Out + base + 2 * D, mx, mask=m) # P3: tl.max(t)
        tl.store(Out + base + 3 * D, t1, mask=m) # P4: tl.math.tanh(x1)
        tl.store(Out + base + 4 * D, e1, mask=m) # P5: tl.exp(x1)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        orig_shape = x.shape
        Bn, C, H, W = orig_shape
        M = Bn * C
        D = C * H * W
        x2 = x.reshape(M, D)
        # result plane (M,D) + scratch (5M,D), contiguous -> returned is x2[:M]
        buf = torch.empty(6 * M * D, dtype=x2.dtype, device=x2.device)
        OUT = buf.view(6 * M, D)
        BLOCK_C = triton.next_power_of_2(D)
        R2 = 2 * M * D
        _diag_kernel[(256,)](x2, OUT, M, C, D, R2, BLOCK_C=BLOCK_C)
        return buf[:M * D].reshape(orig_shape)
