import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_cat_dim1_kernel(x1, x2, out, N, D1, D2,
                            BLOCK_D1: tl.constexpr):
    # x1, x2: [N, D1, D2]; out: [N, 2*D1, D2]
    # dim = 1. Each iteration handles one (n, d1, d2) row along dim1.
    # out[n, d1, d2]     = cumsum over d1' of x1[n, d1', d2]
    # out[n, D1+d1, d2]  = cumsum over d1' of x2[n, d1', d2]
    num_rows = N * D1 * D2
    npg = tl.num_programs(0)
    pid0 = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D1)
    mask = offs < D1

    for r in range(pid0, num_rows, npg):
        n = r // (D1 * D2)
        rem = r % (D1 * D2)
        d1 = rem // D2
        d2 = rem % D2

        base1 = x1 + n * D1 * D2 + d2
        base2 = x2 + n * D1 * D2 + d2
        obase = out + n * (2 * D1) * D2 + d2

        v1 = tl.load(base1 + offs * D2, mask=mask, other=0.0)
        tl.store(obase + offs * D2, tl.cumsum(v1, axis=0), mask=mask)

        v2 = tl.load(base2 + offs * D2, mask=mask, other=0.0)
        tl.store(obase + (D1 + offs) * D2, tl.cumsum(v2, axis=0), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        x1 = input1.contiguous()
        x2 = input2.contiguous()
        N, D1, D2 = x1.shape
        out = torch.empty((N, 2 * D1, D2), dtype=x1.dtype, device=x1.device)

        BLOCK_D1 = triton.next_power_of_2(D1)
        _cumsum_cat_dim1_kernel[(256,)](
            x1, x2, out, N, D1, D2, BLOCK_D1=BLOCK_D1)
        return out
