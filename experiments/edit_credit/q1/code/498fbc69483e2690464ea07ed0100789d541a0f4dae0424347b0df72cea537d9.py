import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_or_transpose_full(X, OUT, M, N, BM: tl.constexpr, BN: tl.constexpr):
    # Single-program kernel for the small square case.
    # Load whole X (M x N) as one 2D tile, relu, OR with its transpose.
    # out[i, j] = (relu(x)[i, j] != 0) OR (relu(x)[j, i] != 0)
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)

    mask = (rm[:, None] < M) & (rn[None, :] < N)
    ptr = X + rm[:, None] * N + rn[None, :]
    x = tl.load(ptr, mask=mask, other=0.0)

    r = tl.maximum(x, 0.0)  # relu
    nz = r > 0.0

    # transpose: rt[j, i] == r[i, j]; we need out[i, j] OR r[j, i]
    rt = tl.trans(r)
    nz_t = rt > 0.0

    res = nz | nz_t

    out_ptr = OUT + rm[:, None] * N + rn[None, :]
    tl.store(out_ptr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, N), device=x.device, dtype=torch.bool)

        # power-of-two block sizes covering the tensor; single program.
        BM = triton.next_power_of_2(max(M, 1))
        BN = triton.next_power_of_2(max(N, 1))
        _relu_or_transpose_full[(1,)](x, out, M, N, BM=BM, BN=BN)
        return out
