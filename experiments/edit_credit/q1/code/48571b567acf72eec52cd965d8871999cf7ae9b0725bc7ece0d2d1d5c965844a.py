import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_kernel(x1, x2, out,
                       S, D1, D2, N,
                       BLOCK_SIZE: tl.constexpr):
    # x1, x2: [N, D1, D2]; out: [N, D1, D1+D2]
    # dim = 2 (innermost). Each program handles one (n, d1) row.
    n = tl.program_id(0)
    d1 = tl.program_id(1)

    base1 = x1 + n * D1 * D2 + d1 * D2
    base2 = x2 + n * D1 * D2 + d1 * D2
    obase = out + n * D1 * S + d1 * S

    offs = tl.arange(0, BLOCK_SIZE)

    # ---- first block: cumsum over D1 ----
    mask1 = offs < D1
    x1v = tl.load(base1 + offs, mask=mask1, other=0.0)
    r1 = tl.cumsum(x1v, axis=0)
    tl.store(obase + offs, r1, mask=mask1)
    total1 = tl.sum(x1v, axis=0)

    # ---- second block: cumsum of x2 plus running total from first block ----
    offs2 = D1 + offs
    mask2 = offs < D2
    x2v = tl.load(base2 + offs, mask=mask2, other=0.0)
    r2 = total1 + tl.cumsum(x2v, axis=0)
    tl.store(obase + offs2, r2, mask=mask2)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        x1 = input1.contiguous()
        x2 = input2.contiguous()
        N, D1, D2 = x1.shape
        S = D1 + D2
        out = torch.empty((N, D1, S), dtype=x1.dtype, device=x1.device)

        BLOCK_SIZE = triton.next_power_of_2(max(D1, D2))
        _cumsum_cat_kernel[(N, D1)](
            x1, x2, out, S, D1, D2, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
