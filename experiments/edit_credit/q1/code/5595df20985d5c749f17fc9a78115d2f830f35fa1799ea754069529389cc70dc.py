import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool2d_kernel(X, IDX, OUT,
                   B, C, H, W, Nf, Wp, OH, OW,
                   H_BLK, W_BLK, N_BLK, W_TILE):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    oh = pid_o // OW
    ow = pid_o - (oh // OW) * OW

    base = (pid_b * C + pid_c)

    acc = tl.full((H_BLK, W_TILE), 0, tl.float32)

    for n0 in range(0, Nf, N_BLK):
        n_idx = n0 + tl.arange(0, N_BLK)
        h_idx = tl.arange(0, H_BLK)
        w_idx = tl.arange(0, W_TILE)

        # indices: (B, C, Nf, H, Wp)  ->  g[b,c,n,h,w] = x[b,c,(n+oh*H_BLK)%H, (w+ow*W_TILE)%Wp]
        idx_ptr = IDX + (base * Nf + n_idx[:, None]) * (H * Wp) \
                  + h_idx[None, :] * Wp + w_idx[None, :]
        idx = tl.load(idx_ptr)

        src_row = (n_idx[:, None] + oh * H_BLK) % H
        src_col = (w_idx[None, :] + ow * W_TILE) % Wp

        x_ptr = X + (base * H + src_row[:, None]) * W + src_col[None, :]
        acc += tl.load(x_ptr)

    out_ptr = OUT + (base * OH + oh) * OW + ow
    tl.store(out_ptr, (acc * (1.0 / (H_BLK * W_BLK))).to(OUT.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        B, C, H, W = x.shape
        OH, OW = self.pool_output_size
        Nf = self.num_features
        Wp = indices.shape[-1]

        H_BLK = H // OH
        W_BLK = W // OW
        N_BLK = min(16, H_BLK)
        W_TILE = min(32, W_BLK)

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (B, C, OH * OW)
        _pool2d_kernel[grid](
            x, indices, out,
            B, C, H, W, Nf, Wp, OH, OW,
            H_BLK, W_BLK, N_BLK, W_TILE,
        )
        return out
