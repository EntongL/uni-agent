import torch
import triton
import triton.language as tl


# Reference operator:  y = x.transpose(dim1, dim2).cumsum(dim=dim2)
#   y[i1][i2] = sum_{i2'=0..i2} x[i1][i2']
# For the episode's 2D case (dim1=0, dim2=1): y[i1][i2] = sum_{i2'<=i2} x[i1][i2']
#
# Grid: (ceil(M/BM), ceil(Nt/BNT)) over the TRANSPOSED layout y[i1][i2].
# Each program builds a local tile:
#   local[i2_local, i1_local] = x[i10+i1_local][i20+i2_local]   (MxBN, contiguous)
# then tl.trans -> (BN, BM), then tl.cumsum along axis 0 (the i2 axis) which is
# exactly the reference's transpose-then-cumsum.  Store y[i1][i2] = tile[i2,i1].
#
# General axis mapping for any dim1/dim2:
#   i1 axis = dim1 (outer index, stride S1),  i2 axis = dim2 (cumsum axis, stride S2)


@triton.jit
def _transpose_cumsum_kernel(
    X, Y,
    S1, S2, M, Nt,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    i10 = pid_m * BM
    i20 = pid_n * BN

    i1l = tl.arange(0, BM)
    i2l = tl.arange(0, BN)

    i1 = i10 + i1l
    i2 = i20 + i2l
    m_mask = i1 < M
    n_mask = i2 < Nt

    # local[i2_local, i1_local] = x[i1][i2]  (M x BN)
    tile = tl.load(X + i1[:, None] * S1 + i2[None, :] * S2,
                   mask=m_mask[:, None] & n_mask[None, :], other=0)
    # transpose -> (BN, BM); cumsum along i2 (axis 0)
    tile_t = tl.trans(tile)                       # (BN, BM)
    cum = tl.cumsum(tile_t, 0)                    # (BN, BM)
    cum_t = tl.trans(cum)                         # (BM, BN) back to [i1,i2]

    tl.store(Y + i1[:, None] * S1 + i2[None, :] * S2,
             cum_t, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        nd = x.dim()
        S1 = x.stride(self.dim1)
        S2 = x.stride(self.dim2)
        M = x.shape[self.dim1]
        Nt = x.shape[self.dim2]
        # out has the same shape as x (transpose is an in-place-permutation view)
        out = torch.empty_like(x)

        BM = min(64, triton.next_power_of_2(max(M, 1)))
        BN = min(128, triton.next_power_of_2(max(Nt, 1)))
        grid = (triton.cdiv(M, BM), triton.cdiv(Nt, BN))
        _transpose_cumsum_kernel[grid](x, out, S1, S2, M, Nt, BM=BM, BN=BN)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
