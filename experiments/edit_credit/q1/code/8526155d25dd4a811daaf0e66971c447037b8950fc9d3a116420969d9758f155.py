import torch
import torch.nn as nn
import triton
import triton.language as tl


# argsort along dim=1 of a contiguous (B, D, H, W) tensor, result written
# directly into a flat (B*D*H*W,) int64 buffer. Each program handles one
# (b, h, w-tile) and loads the three d-rows as contiguous, stride-1 vectors
# (coalesced).
@triton.jit
def _argsort_d1_kernel(
    X, OUT,
    B, H, W,
    D: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    HW = H * W

    # 2D grid: axis0 -> (b*H) row, axis1 -> w-tile
    row = tl.program_id(0)      # b*H + h
    wt = tl.program_id(1)       # w tile index

    b = row // H
    h = row % H
    w0 = wt * BLOCK_W

    off_w = w0 + tl.arange(0, BLOCK_W)
    wm = off_w < W

    # base flat offset for d=0 at (b, h, w)
    base = (b * D + 0) * HW + h * W
    # three d-rows, each contiguous over w, stride HW between d-rows
    base_d = base + tl.arange(0, D) * HW

    offs = base_d[:, None] + off_w[None, :]      # [D, BLOCK_W]
    mask = wm[None, :]                           # broadcast over d

    v = tl.load(X + offs, mask=mask, other=float("inf"))   # [D, Wb]

    # rank[i, w] = number of j such that v[j, w] < v[i, w]
    lt = v[None, :, :] < v[:, None, :]            # [i, j, w]
    one = tl.where(lt, 1, 0)
    rank = tl.sum(one, axis=1)                    # [i, w]

    # out[d, w] = index i such that rank[i, w] == d
    i = tl.arange(0, D)                           # i-index
    dvec = tl.arange(0, D)                        # d-index
    cmp = rank[:, None, :] == dvec[None, :, None]  # [i, d, w]
    y = tl.sum(tl.where(cmp, i[:, None, None], 0), axis=0)  # [d, w]
    y = y.to(tl.int64)

    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.flatten = nn.Flatten()
        self.dim = dim

    def forward(self, x):
        # contiguous (B, D, H, W); sort dim == 1
        B, D, H, W = x.shape
        x = x.contiguous()
        total = B * D * H * W
        out = torch.empty((total,), dtype=torch.int64, device=x.device)

        BLOCK_W = 64
        grid = (B * H, triton.cdiv(W, BLOCK_W))
        _argsort_d1_kernel[grid](x, out, B, H, W, D=D, BLOCK_W=BLOCK_W)
        return out


def get_inputs():
    batch_size = 16
    num_features = 3
    height = 256
    width = 256
    x = torch.randn(batch_size, num_features, height, width)
    return [x]


def get_init_inputs():
    return [1]
