import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _compute_channel_stats_kernel(
    x_ptr, mean_ptr, rstd_ptr,
    N, C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    c = tl.program_id(0)
    # Compute mean and variance for channel c across N*H*W elements
    total_elements = N * H * W
    base = c * H * W

    total = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for offset in range(0, total_elements, BLOCK_SIZE):
        indices = offset + tl.arange(0, BLOCK_SIZE)
        mask = indices < total_elements
        # x is [N, C, H, W], channel c starts at c*H*W
        # But we need to gather x[n, c, h, w] for all n, h, w
        # Layout: x[n, c, h, w] is at n*C*H*W + c*H*W + h*W + w
        # For a fixed c, the elements are at positions:
        # n*C*H*W + c*H*W + h*W + w for n in [0,N), h in [0,H), w in [0,W)
        # This is not contiguous, so we need to compute indices carefully
        # index in the flattened array for element (n, h, w) of channel c:
        # n * C * H * W + c * H * W + h * W + w
        # Let's iterate over n, then h*w
        # Actually, let's just do it element by element with proper indexing

        # For simplicity, let's compute n, h, w from the linear index
        # linear index i -> n = i // (H*W), hw = i % (H*W), h = hw // W, w = hw % W
        n_idx = indices // (H * W)
        hw_idx = indices % (H * W)
        h_idx = hw_idx // W
        w_idx = hw_idx % W

        addr = n_idx * C * H * W + c * H * W + h_idx * W + w_idx
        vals = tl.load(x_ptr + addr, mask=mask, other=0.0).to(tl.float32)
        total += vals
        total_sq += vals * vals

    mean = tl.sum(total) / total_elements
    var = tl.sum(total_sq) / total_elements - mean * mean
    rstd = 1.0 / tl.sqrt(var + 1e-5)

    tl.store(mean_ptr + c, mean)
    tl.store(rstd_ptr + c, rstd)


@triton.jit
def _bn_avgpool_kernel(
    x_ptr, weight_ptr, bias_ptr, mean_ptr, rstd_ptr,
    out_ptr,
    N, C, H, W, OH, OW,
    kernel_size, stride,
    eps,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    mean = tl.load(mean_ptr + c)
    rstd = tl.load(rstd_ptr + c)
    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)

    for oh in range(0, OH):
        for ow in range(0, OW):
            h_start = oh * stride
            w_start = ow * stride

            h_offsets = tl.arange(0, 4)
            w_offsets = tl.arange(0, 4)
            mask_h = h_offsets < kernel_size
            mask_w = w_offsets < kernel_size
            mask = mask_h[:, None] & mask_w[None, :]

            h_pos = h_start + h_offsets
            w_pos = w_start + w_offsets

            in_bounds = (h_pos < H) & (w_pos < W)
            mask = mask & in_bounds[:, None] & in_bounds[None, :]

            base = n * C * H * W + c * H * W
            window = tl.load(
                x_ptr + base + h_pos[:, None] * W + w_pos[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)

            normalized = (window - mean) * rstd * weight + bias
            pool_result = tl.sum(normalized) / (kernel_size * kernel_size)

            out_offset = n * C * OH * OW + c * OH * OW + oh * OW + ow
            tl.store(out_ptr + out_offset, pool_result)


class ModelNew(nn.Module):
    def __init__(self, in_channels, num_units, kernel_size, stride):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(in_channels)
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride)
        self.num_units = num_units
        self.kernel_size = kernel_size
        self.stride = stride
        self.in_channels = in_channels

    def forward(self, x):
        N, C, H, W = x.shape
        OH = (H - self.kernel_size) // self.stride + 1
        OW = (W - self.kernel_size) // self.stride + 1

        device = x.device
        mean = torch.empty(C, device=device, dtype=torch.float32)
        rstd = torch.empty(C, device=device, dtype=torch.float32)
        out = torch.empty((N, C, OH, OW), device=device, dtype=x.dtype)

        # Step 1: compute per-channel mean and rstd
        _compute_channel_stats_kernel[(C,)](
            x, mean, rstd,
            N, C, H, W,
            BLOCK_SIZE=1024,
        )

        # Step 2: apply BN + avg pool
        grid = (N, C)
        _bn_avgpool_kernel[grid](
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            mean, rstd,
            out,
            N, C, H, W, OH, OW,
            self.kernel_size, self.stride,
            self.batch_norm.eps,
        )
        return out
