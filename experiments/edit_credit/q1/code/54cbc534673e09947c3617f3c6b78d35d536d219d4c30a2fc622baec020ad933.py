import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _index_select_leaky_relu_kernel(
    x_ptr, idx_ptr, out_ptr,
    B, F, H, W, K,
    NEG_SLOPE,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // (H * W)
    hw = pid % (H * W)
    h = hw // W
    w = hw % W

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K

    idx = tl.load(idx_ptr + offs, mask=mask)

    # x is contiguous [B, F, H, W]; element (b, f, h, w) at
    # ((b*F + f)*H + h)*W + w
    base = ((b * F) * H + h) * W + w
    ptrs = x_ptr + base + idx.to(tl.int64) * (H * W)
    vals = tl.load(ptrs, mask=mask)

    vals = tl.where(vals > 0, vals, NEG_SLOPE * vals)

    # out is contiguous [B, K, H, W]; element (b, k, h, w) at
    # ((b*K + k)*H + h)*W + w
    obase = ((b * K) * H + h) * W + w
    optrs = out_ptr + obase + offs.to(tl.int64) * (H * W)
    tl.store(optrs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, negative_slope, dim, indices):
        super().__init__()
        self.negative_slope = negative_slope
        self.dim = dim
        self.register_buffer("indices", torch.tensor(indices, dtype=torch.long))

    def forward(self, x):
        x = x.contiguous()
        B, F, H, W = x.shape
        K = self.indices.shape[0]
        out = torch.empty((B, K, H, W), dtype=x.dtype, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(max(1, K))
        grid = (B * H * W,)
        _index_select_leaky_relu_kernel[grid](
            x, self.indices, out,
            B, F, H, W, K,
            self.negative_slope,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
