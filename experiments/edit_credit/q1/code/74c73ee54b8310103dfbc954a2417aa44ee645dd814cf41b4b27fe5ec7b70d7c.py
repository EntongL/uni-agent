import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_cumsum_kernel(X, Out,
                             K, J,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid_j = tl.program_id(0)
    pid_kb = tl.program_id(1)

    j0 = pid_j * BN
    j_off = tl.arange(0, BN)
    k0 = pid_kb * BM
    k_off = tl.arange(0, BM)

    # tile of x at [k0:k0+BM, j0:j0+BN] -> shape (BM, BN)
    tile = tl.load(X + k_off[:, None] * J + (j0 + j_off)[None, :])
    # inclusive prefix along k (rows) -> cumulative sum along output dim2
    cs = tl.cumsum(tile, axis=0)
    # output[i,j] = cs[k, j] where i = K-1-k
    out_k = K - 1 - k_off
    tl.store(Out + out_k[:, None] * J + (j0 + j_off)[None, :], cs)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        K, J = x.shape
        out = torch.empty_like(x)
        BM = 64
        BN = 64
        grid = (triton.cdiv(J, BN), triton.cdiv(K, BM))
        _transpose_cumsum_kernel[grid](x, out, K, J, BM=BM, BN=BN)
        return out
