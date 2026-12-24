import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_avgpool_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    kernel_size, stride,
    eps,
    BLOCK_OW: tl.constexpr,
    BLOCK_STATS: tl.constexpr,
):
    c = tl.program_id(0)
    spatial_id = tl.program_id(1)
    num_ow_blocks = (OW + BLOCK_OW - 1) // BLOCK_OW
    oh = spatial_id // num_ow_blocks
    ow_block = spatial_id % num_ow_blocks
    ow_start = ow_block * BLOCK_OW

    # Compute batch statistics for channel c over all N samples
    total_elements = N * H * W
    sum_val = tl.zeros((), dtype=tl.float32)
    sum_sq = tl.zeros((), dtype=tl.float32)
    for start in range(0, total_elements, BLOCK_STATS):
        offs = start + tl.arange(0, BLOCK_STATS)
        mask = offs < total_elements
        n_idx = offs // (H * W)
        hw_idx = offs % (H * W)
        addr = n_idx * (C * H * W) + c * (H * W) + hw_idx
        vals = tl.load(x_ptr + addr, mask=mask, other=0.0)
        sum_val += tl.sum(vals)
        sum_sq += tl.sum(vals * vals)

    batch_mean = sum_val / total_elements
    batch_var = sum_sq / total_elements - batch_mean * batch_mean
    inv_std = 1.0 / tl.sqrt(batch_var + eps)

    in_h0 = oh * stride

    offs_ow = tl.arange(0, BLOCK_OW)
    ow_vals = ow_start + offs_ow
    ow_mask = ow_vals < OW

    # Loop over all N samples
    for n in range(0, N):
        acc = tl.zeros((BLOCK_OW,), dtype=tl.float32)
        for kh in tl.range(0, kernel_size):
            h = in_h0 + kh
            if h < H:
                for kw in tl.range(0, kernel_size):
                    w_vals = ow_vals * stride + kw
                    w_mask = (w_vals < W) & ow_mask
                    ptrs = x_ptr + ((n * C + c) * H + h) * W + w_vals
                    vals = tl.load(ptrs, mask=w_mask, other=0.0)
                    vals = (vals - batch_mean) * inv_std
                    acc += vals

        count = kernel_size * kernel_size
        result = acc / count

        out_ptrs = out_ptr + ((n * C + c) * OH + oh) * OW + ow_vals
        tl.store(out_ptrs, result, mask=ow_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.in_channels = in_channels
        self.num_units = num_units
        self.kernel_size = kernel_size
        self.stride = stride
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        k = self.kernel_size
        s = self.stride
        OH = (H - k) // s + 1
        OW = (W - k) // s + 1

        out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.float32)

        BLOCK_OW = 2
        num_ow_blocks = (OW + BLOCK_OW - 1) // BLOCK_OW
        grid = (C, OH * num_ow_blocks)
        _bn_avgpool_kernel[grid](
            x, out,
            N, C, H, W, OH, OW,
            k, s,
            self.eps,
            BLOCK_OW=BLOCK_OW,
            BLOCK_STATS=1024,
        )
        return out
