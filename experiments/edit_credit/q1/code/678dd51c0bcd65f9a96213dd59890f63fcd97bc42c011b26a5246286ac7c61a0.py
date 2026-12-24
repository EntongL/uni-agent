import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_prod_kernel(
    Xp,
    Op,
    N,                  # real number of features (cols)
    sgn,                # host sign factor: (-1)^N in {+1.0, -1.0}
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    base = Xp + row * N

    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(base + offs, mask=mask, other=0.0)

    # ---- numerically stable logsumexp over the REAL feature lanes ----
    xm = tl.where(mask, x, float('-inf'))
    x_max = tl.max(xm, 0)
    et = tl.exp(tl.where(mask, x - x_max, float('-inf')))   # padded lanes -> exp(-inf)=0
    L = x_max + tl.log(tl.sum(et, 0))                        # logsumexp

    # log_softmax value per element is x_i - L; for log_softmax this is <= 0 on real lanes,
    # strictly < 0 for finite distinct data. Product sign is therefore (-1)^N (host `sgn`).
    # Magnitude = prod_i |ls_i| = exp(sum_i log(|ls_i|)); padded lanes use |.|=1 -> log 0.
    magarg = tl.where(mask, tl.abs(x - L), 1.0)              # real: |ls_i| ; padded: 1.0
    lg = tl.where(magarg > 0.0, tl.log(magarg), float('-inf'))  # log(0)->-inf => factor 0
    logsum = tl.sum(lg, 0)
    magnitude = tl.exp(logsum)

    res = sgn * magnitude
    tl.store(Op + row, res)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]

        BLOCK_N = max(1, triton.next_power_of_2(N))
        sgn = -1.0 if (N % 2 == 1) else 1.0

        out = torch.empty((M,), device=x.device, dtype=x.dtype)

        _logsoftmax_prod_kernel[(M,)](
            x,
            out,
            N,
            sgn,
            BLOCK_N=BLOCK_N,
        )
        return out
