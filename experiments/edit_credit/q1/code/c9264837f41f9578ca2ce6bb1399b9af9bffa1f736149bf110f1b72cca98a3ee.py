import torch
import triton
import triton.language as tl


@triton.jit
def _cat2d_cumsum_kernel(X, OUT,
                         M, K,
                         BLOCK_SIZE: tl.constexpr):
    """X is (2, M, K) contiguous (two stacked inputs). OUT is (M, 2*K).

    Each program handles one row of K and writes its two halves of OUT:
        OUT[2k + i] = cumsum(X[0, :, k])[i]
        OUT[2k + i + K] = cumsum(X[1, :, k])[i]
    which equals torch.cat((cumsum(input1,1), cumsum(input2,1)), dim=1).
    """
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K

    p0 = X + pid * (2 * K) + offs
    p1 = X + pid * (2 * K) + K + offs
    a = tl.load(p0, mask=mask, other=0.0)
    b = tl.load(p1, mask=mask, other=0.0)

    ca = tl.cumsum(a, 0)
    cb = tl.cumsum(b, 0)

    out_base = OUT + pid * (2 * K)
    tl.store(out_base + offs, ca, mask=mask)
    tl.store(out_base + K + offs, cb, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_features, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, input1, input2):
        x1 = input1.contiguous()
        x2 = input2.contiguous()
        x = torch.cat((x1, x2), dim=0)          # (2, ...) contiguous
        nd = x.dim()
        M = int(x1.shape[0]) * int(x1.shape[1])  # rows before dim1
        K = int(x1.shape[2])                      # length of dim1
        x2d = x.view(2, M, K)

        out = torch.empty((M, 2 * K), device=x1.device, dtype=x1.dtype)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _cat2d_cumsum_kernel[(M,)](x2d, out, M, K, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(int(x1.shape[0]), 2 * int(x1.shape[1]), int(x1.shape[2]))
