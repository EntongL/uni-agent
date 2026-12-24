import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pool2d_kernel(X, IDX, OUT,
                   B, C, H, W, NF, Wp, OH, OW,
                   H_BLK, W_BLK, W_TILE):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    oh = pid_o // OW
    ow = pid_o - (oh // OW) * OW

    base = (pid_b * C + pid_c)

    acc = tl.zeros((H_BLK, W_TILE), dtype=tl.float32)

    for n in range(NF):
        h_idx = tl.arange(0, H_BLK)
        w_idx = tl.arange(0, W_TILE)

        idx_ptr = IDX + ((base * NF + n) * H + h_idx) * Wp + w_idx
        idx = tl.load(idx_ptr)

        src_row = (n + oh * H_BLK) % H
        src_col = (w_idx + ow * W_TILE) % Wp

        x_ptr = X + (base * H + src_row) * W + src_col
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
        W_TILE = min(32, W_BLK)

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (B, C, OH * OW)
        _pool2d_kernel[grid](
            x, indices, out,
            B, C, H, W, Nf, Wp, OH, OW,
            H_BLK, W_BLK, W_TILE,
        )
        return out
