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

    bw = tl.arange(0, K_BLOCK)
    k = tl.arange(0, K_BLOCK)

    bw_start = (ow * W) // OW
    bw_end = ((ow + 1) * W) // OW
    bh_start = (oh * K) // OH
    bh_end = ((oh + 1) * K) // OH

    bw_val = bw_start + bw
    bw_m = bw < (bw_end - bw_start)
    k_m = k < K

    # indices tensor shape (B, C, K, W), contiguous
    idx_base = idx_ptr + b * (C * K * W) + c * (K * W)
    idxv = tl.load(idx_base + k[:, None] * W + bw_val[None, :],
                   mask=k_m[:, None] & bw_m[None, :], other=0)
    idxv = idxv.to(tl.int32)

    # x tensor shape (B, C, H, W), contiguous; gather dim=2 uses idxv into [0,H)
    xv = tl.load(x_ptr + b * (C * H * W) + c * (H * W)
                 + idxv[:, None] * W + bw_val[None, :],
                 mask=k_m[:, None] & bw_m[None, :], other=0.0)

    acc = tl.sum(xv, axis=0)
    denom = (bh_end - bh_start) * (bw_end - bw_start) * K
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
        K_BLOCK = triton.next_power_of_2(max(1, K))

        grid = (OH, OW, C * B)
        _adaptive_avgpool_gather_kernel[grid](
            x, indices, out,
            H, W, OH, OW, K, C, B, K_BLOCK,
        )
        return out
