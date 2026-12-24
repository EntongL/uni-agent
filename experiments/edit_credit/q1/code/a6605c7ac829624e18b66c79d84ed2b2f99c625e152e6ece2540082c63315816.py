import torch
import triton
import triton.language as tl


@triton.jit
def _tc_cumsum_01_kernel(X, OUT, M, N, dim2, BLOCK_J: tl.constexpr):
    # Transpose dim1=0 <-> dim2=1 then cumsum along dim2.
    # x shape (M, N).  out[j][i] = sum_{k=0..j} x[k][i]
    pi = tl.program_id(0)  # i in [0, M)
    jj = tl.arange(0, BLOCK_J)
    jmask = jj < N
    vals = tl.load(X + (jj * M + pi), mask=jmask, other=0.0)
    cs = tl.cumsum(vals, axis=0)
    tl.store(OUT + (pi * N + jj), cs, mask=jmask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        dim1 = self.dim1
        dim2 = self.dim2
        if dim1 < 0:
            dim1 += x.dim()
        if dim2 < 0:
            dim2 += x.dim()

        # Primary path: 2-D, transpose(0,1) then cumsum along axis 1.
        if x.dim() == 2 and dim1 == 0 and dim2 == 1:
            M, N = x.shape
            out = torch.empty((N, M), device=x.device, dtype=x.dtype)
            BJ = triton.next_power_of_2(max(M, 1))
            _tc_cumsum_01_kernel[(N,)](x, out, M, N, dim2, BLOCK_J=BJ)
            return out

        # Generic fallback for other dimension pairs: reference semantics.
        return torch.cumsum(torch.transpose(x, dim1, dim2), dim=dim2)
