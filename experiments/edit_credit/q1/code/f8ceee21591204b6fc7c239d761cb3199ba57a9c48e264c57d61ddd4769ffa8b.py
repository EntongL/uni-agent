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
    #
    # The prefix is built order-independently with tl.sum of a
    # rank-1 (index i, value j) matrix  M[i,j] = v[j] if j<i else 0.
    #   prefix[i] = sum_j M[i,j]  -> tl.sum(M, axis=1)
    # Each row i is independent, so the per-element prefix is exact
    # regardless of the reduction tree order, avoiding any tl.cumsum
    # axis-order / layout dependence on the NPU backend.
    pid = tl.program_id(0)
    n = pid // D1
    d1 = pid % D1

    base1 = x1 + n * D1 * D2 + d1 * D2
    base2 = x2 + n * D1 * D2 + d1 * D2
    obase = out + n * D1 * S + d1 * S

    offs = tl.arange(0, BLOCK)
    m1 = offs < D1
    m2 = offs < D2
    i = offs[:, None]
    j = offs[None, :]

    # ---- block 1: x1 prefix over D1 ----
    v1 = tl.load(base1 + offs, mask=m1, other=0.0)
    M1 = tl.where(i < j, v1[None, :], 0.0)              # [BLOCK, BLOCK]
    p1 = tl.sum(M1, axis=1)                             # prefix before i  [BLOCK]
    tl.store(obase + offs, p1 + v1, mask=m1)

    # ---- block 2: x2 prefix + running total of block 1 ----
    v2 = tl.load(base2 + offs, mask=m2, other=0.0)
    M2 = tl.where(i < j, v2[None, :], 0.0)
    p2 = tl.sum(M2, axis=1)
    total = tl.sum(tl.where(m1[None, :], v1[None, :], 0.0), axis=1)
    tl.store(obase + D1 + offs, p2 + v2 + total, mask=m2)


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

        BLOCK = triton.next_power_of_2(max(D1, D2))
        _cumsum_cat_dim2_kernel[(N * D1,)](
            x1, x2, out, D1, D2, S, BLOCK=BLOCK)
        return out
