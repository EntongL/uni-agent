import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(X, IDX, OUT,
                        H, W, N, OH, OW, PO,
                        BLOCK_N, BLOCK_J,
                        BLOCK_N_FULL: tl.constexpr, BLOCK_J_FULL: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    # tile of gathered rows [n, j]  ->  y[b,c,n,j] = x[b,c, idx[b,c,n,j], j]
    n_off = tl.arange(0, BLOCK_N)
    j_off = tl.arange(0, BLOCK_J)
    idx_base = IDX + ((b * N) + c) * W
    x_base = X + (b * H + c) * W
    idx = tl.load(idx_base + n_off[:, None] * W + j_off[None, :],
                  mask=(n_off[:, None] < N) & (j_off[None, :] < W), other=0).to(tl.int32)
    valid = (idx >= 0) & (idx < H)
    vals = tl.load(x_base + idx * W + j_off[None, :], mask=valid, other=0.0)

    # output element: for (n in [oh*PO,(oh+1)*PO), j in [ow*PO,(ow+1)*PO)) sum y[b,c,n,j]
    nq = oh * PO
    jq = ow * PO
    pn = tl.arange(0, PO)
    pj = tl.arange(0, PO)
    nsel = (n_off[None, :] >= nq) & (n_off[None, :] < nq + PO)
    jsel = (j_off[None, :] >= jq) & (j_off[None, :] < jq + PO)
    # m[i,j] = sum_n pn[i]==n & nsel[n] * sum_j pj[j]==j & jsel[j]
    m = tl.sum(tl.where(pn[:, None] == n_off[None, :], nsel, 0), 1) * \
        tl.sum(tl.where(pj[None, :] == j_off[None, :], jsel, 0), 1)
    acc = tl.sum(tl.sum(tl.where(m, vals, 0.0), 0), 1)  # [PO]
    acc = tl.sum(acc) / (PO * PO)
    tl.store(OUT + (b * OH + c) * OW + ow, acc)


def _run(x, indices, gather_dim, OH, OW, PO, N, H, W, C):
    B = x.shape[0]
    x32 = x.contiguous().float()
    idx32 = indices.contiguous()
    out = torch.empty((B, C, OH, OW), dtype=torch.float32, device=x.device)
    BLOCK_N = triton.next_power_of_2(N)
    BLOCK_J = triton.next_power_of_2(W)
    grid = (B, C, OH, OW)
    _gather_pool_kernel[grid](x32, idx32, out, H, W, N, OH, OW, PO,
                              BLOCK_N, BLOCK_J, BLOCK_N, BLOCK_J)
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
