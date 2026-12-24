import torch
import triton
import triton.language as tl


@triton.jit
def _cat2d_cumsum_kernel(X1, X2, OUT,
                         N1, K,
                         BLOCK_SIZE: tl.constexpr):
    """Two stacked inputs X1, X2 of shape (N1, K). OUT shape (N1, 2*K).

    For each row n, write the two independent 1-D inclusive cumsums:
        OUT[n, i]        = cumsum(X1[n, :])[i]
        OUT[n, K + i]    = cumsum(X2[n, :])[i]
    Reads the original inputs directly; never forms an intermediate cat.
    """
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K

    base = pid * K
    a = tl.load(X1 + base + offs, mask=mask, other=0.0)
    b = tl.load(X2 + base + offs, mask=mask, other=0.0)

    ca = tl.cumsum(a, 0)
    cb = tl.cumsum(b, 0)

    obase = pid * (2 * K)
    tl.store(OUT + obase + offs, ca, mask=mask)
    tl.store(OUT + obase + K + offs, cb, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        x1 = input1.contiguous()
        x2 = input2.contiguous()
        N1 = int(x1.shape[0])
        K = int(x1.shape[1])

        out = torch.empty((N1, 2 * K), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _cat2d_cumsum_kernel[(N1,)](x1, x2, out, N1, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
