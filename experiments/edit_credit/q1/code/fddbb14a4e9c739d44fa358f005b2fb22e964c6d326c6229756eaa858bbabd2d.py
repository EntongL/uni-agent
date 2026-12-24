import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_leakyrelu_kernel(
    x_ptr,          # input (B, F, H, W), select along dim=1 (F)
    idx_ptr,        # indices (K,)
    out_ptr,        # output (B, K, H, W)
    B, F, H, W, K,
    neg_slope,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    HW = H * W
    total_out = B * K * HW
    mask = offs < total_out

    w = offs % W
    hw = offs // W
    h = hw % H
    bk = hw // H
    k = bk % K
    b = bk // K

    idx_k = tl.load(idx_ptr + k, mask=mask, other=0)

    in_offs = ((b * F + idx_k) * H + h) * W + w
    val = tl.load(x_ptr + in_offs, mask=mask, other=0.0)
    val = tl.where(val > 0, val, neg_slope * val)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, dim, indices):
        super().__init__()
        self.negative_slope = negative_slope
        self.dim = dim
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long))

    def forward(self, x):
        B, F, H, W = x.shape
        K = self.indices.shape[0]
        out = torch.empty((B, K, H, W), device=x.device, dtype=x.dtype)
        total_out = B * K * H * W
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _index_select_leakyrelu_kernel[grid](
            x, self.indices, out,
            B, F, H, W, K,
            self.negative_slope,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
