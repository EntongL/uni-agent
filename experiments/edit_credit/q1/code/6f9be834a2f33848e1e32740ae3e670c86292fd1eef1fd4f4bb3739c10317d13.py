import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool_gather_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    K: tl.constexpr,
    C: tl.constexpr,
    B: tl.constexpr,
    K_BLOCK: tl.constexpr,
):
    oh = tl.program_id(0)
    ow = tl.program_id(1)
    cb = tl.program_id(2)
    b = cb // C
    c = cb % C

    j = tl.arange(0, K_BLOCK)   # input column index (== gathered col), 0..K_BLOCK-1
    k = tl.arange(0, K_BLOCK)   # gathered-row index, 0..K_BLOCK-1

    # Per-cell output window in the gathered (K x W) plane.
    bh_start = (oh * K) // OH
    bh_end = ((oh + 1) * K) // OH
    bw_start = (ow * W) // OW
    bw_end = ((ow + 1) * W) // OW

    row = bh_start + k          # gathered row in [0, K)
    col = bw_start + j          # input column in [0, W)
    row_m = k < (bh_end - bh_start)
    col_m = j < (bw_end - bw_start)
    mask2d = row_m[:, None] & col_m[None, :]

    # indices shape (B, C, K, W), contiguous; idxv[k, j] in [0, H)
    idx_base = idx_ptr + b * (C * K * W) + c * (K * W)
    idxv = tl.load(idx_base + row[:, None] * W + col[None, :],
                   mask=mask2d, other=0).to(tl.int32)

    # x shape (B, C, H, W); gathered[k, j] = x[b, c, idxv[k, j], col]
    xv = tl.load(x_ptr + b * (C * H * W) + c * (H * W)
                 + idxv * W + col[None, :],
                 mask=mask2d, other=0.0)

    acc = tl.sum(xv)
    denom = (bh_end - bh_start) * (bw_end - bw_start)
    res = acc / denom

    out_off = b * (C * OH * OW) + c * (OH * OW) + oh * OW + ow
    tl.store(out_ptr + out_off, res)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        OH, OW = self.pool_output_size
        B, C, H, W = x.shape
        K = indices.shape[2]

        out = x.new_empty((B, C, OH, OW))
        K_BLOCK = triton.next_power_of_2(K)

        grid = (OH, OW, C * B)
        _adaptive_avgpool_gather_kernel[grid](
            x, indices, out,
            H, W, OH, OW, K, C, B, K_BLOCK,
        )
        return out
