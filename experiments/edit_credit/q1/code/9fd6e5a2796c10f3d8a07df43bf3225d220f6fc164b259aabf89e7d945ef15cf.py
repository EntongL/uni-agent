import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_dim2_kernel(x1, x2, out, D1, D2, S,
                            BLOCK: tl.constexpr):
    # x1, x2: [N, D1, D2]; out: [N, D1, D1+D2];  dim = 2 (innermost).
    # Each program handles one (n, d1) row along the innermost dim2.
    #   out[n, d1, i]       = cumsum_{k<=i} x1[n, d1, k]
    #   out[n, d1, D2+i]    = sum(x1[n, d1, :]) + cumsum_{k<=i} x2[n, d1, k]
    # The second block continues the running total of the first block, which
    # is exactly torch.cat((cumsum(x1), cumsum(x2)), dim=2).
    pid = tl.program_id(0)
    n = pid // D1
    d1 = pid % D1

    base1 = x1 + n * D1 * D2 + d1 * D2
    base2 = x2 + n * D1 * D2 + d1 * D2
    obase = out + n * D1 * S + d1 * S

    offs = tl.arange(0, BLOCK)
    m1 = offs < D1
    m2 = offs < D2

    # ---- block 1: prefix of x1 over D1 ----
    v1 = tl.load(base1 + offs, mask=m1, other=0.0)
    tl.store(obase + offs, tl.cumsum(v1, axis=0), mask=m1)

    # ---- block 2: prefix of x2 plus the running total of block 1 ----
    v2 = tl.load(base2 + offs, mask=m2, other=0.0)
    total = tl.sum(v1, axis=0)
    tl.store(obase + D1 + offs, total + tl.cumsum(v2, axis=0), mask=m2)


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

        # Fixed launch block; no min()/max() in the launch path.
        BLOCK = 128
        _cumsum_cat_dim2_kernel[(N * D1,)](
            x1, x2, out, D1, D2, S, BLOCK=BLOCK)
        return out
