import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(X, IDX, OUT,
                        C, H, W, N, OH, OW,
                        BLOCK_N: tl.constexpr, BLOCK_J: tl.constexpr, PO: tl.constexpr):
    bc = tl.program_id(0)
    oh = tl.program_id(1)
    ow = tl.program_id(2)
    b = bc // C
    c = bc % C

    # tile of gathered rows [n, j]  ->  y[b,c,n,j] = x[b,c, idx[b,c,n,j], j]
    n_off = tl.arange(0, BLOCK_N)
    j_off = tl.arange(0, BLOCK_J)
    idx_base = IDX + ((b * C + c) * N) * W
    x_base = X + (b * C + c) * H * W
    idx = tl.load(idx_base + n_off[:, None] * W + j_off[None, :],
                  mask=(n_off[:, None] < N) & (j_off[None, :] < W), other=0).to(tl.int32)
    valid = (idx >= 0) & (idx < H)
    vals = tl.load(x_base + idx * W + j_off[None, :], mask=valid, other=0.0)

    # out[b,c,oh,ow] = mean over n in [oh*PO,(oh+1)*PO), j in [ow*PO,(ow+1)*PO) of y[b,c,n,j]
    nq = oh * PO
    jq = ow * PO
    jmask = (j_off >= jq) & (j_off < jq + PO)              # [BLOCK_J]
    acc = tl.zeros((1,), dtype=tl.float32)                 # scalar accumulator
    for i in tl.range(0, PO):
        nmask = (n_off == (nq + i))[:, None] & jmask[None, :]   # [BLOCK_N, BLOCK_J]
        acc += tl.sum(tl.sum(tl.where(nmask, vals, 0.0), 1), 0)  # scalar
    tl.store(OUT + (b * C + c) * OH * OW + oh * OW + ow, acc / (PO * PO))


def _run(x, indices, gather_dim, OH, OW, PO, N, H, W, C):
    B = x.shape[0]
    x32 = x.contiguous()
    idx32 = indices.contiguous()
    out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
    BLOCK_N = triton.next_power_of_2(N)
    BLOCK_J = triton.next_power_of_2(W)
    grid = (B * C, OH, OW)
    _gather_pool_kernel[grid](x32, idx32, out, C, H, W, N, OH, OW,
                              BLOCK_N, BLOCK_J, PO)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)

    def forward(self, x, indices):
        if self.gather_dim != 2:
            y = torch.gather(x, self.gather_dim, indices)
            return self.pool(y)
        B, C, H, W = x.shape
        N = self.num_features
        OH, OW = self.pool_output_size
        PO = H // OH  # uniform stride per output cell
        return _run(x, indices, self.gather_dim, OH, OW, PO, N, H, W, C)
