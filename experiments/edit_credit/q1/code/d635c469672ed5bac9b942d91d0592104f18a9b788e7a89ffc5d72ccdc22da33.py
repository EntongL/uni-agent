import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_avgpool_fused_kernel(
    x_ptr, weight_ptr, bias_ptr,
    out_ptr,
    N, C, H, W, OH, OW,
    kernel_size, stride,
    eps,
    training,
    running_mean_ptr, running_var_ptr,
    BLOCK_N: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)

    if training:
        # Compute batch stats for this channel using float64 accumulation
        total_elements = N * H * W
        total = tl.zeros((BLOCK_N,), dtype=tl.float64)
        for offset in range(0, total_elements, BLOCK_N):
            indices = offset + tl.arange(0, BLOCK_N)
            mask = indices < total_elements
            n_idx = indices // (H * W)
            hw_idx = indices % (H * W)
            h_idx = hw_idx // W
            w_idx = hw_idx % W
            addr = n_idx * C * H * W + c * H * W + h_idx * W + w_idx
            vals = tl.load(x_ptr + addr, mask=mask, other=0.0).to(tl.float64)
            total += vals
        mean = tl.sum(total) / total_elements

        total_sq = tl.zeros((BLOCK_N,), dtype=tl.float64)
        for offset in range(0, total_elements, BLOCK_N):
            indices = offset + tl.arange(0, BLOCK_N)
            mask = indices < total_elements
            n_idx = indices // (H * W)
            hw_idx = indices % (H * W)
            h_idx = hw_idx // W
            w_idx = hw_idx % W
            addr = n_idx * C * H * W + c * H * W + h_idx * W + w_idx
            vals = tl.load(x_ptr + addr, mask=mask, other=0.0).to(tl.float64)
            diff = vals - mean
            total_sq += diff * diff
        var = tl.sum(total_sq) / (total_elements - 1)
        rstd = (1.0 / tl.sqrt(var + eps)).to(tl.float32)
        mean = mean.to(tl.float32)
    else:
        mean = tl.load(running_mean_ptr + c)
        var = tl.load(running_var_ptr + c)
        rstd = 1.0 / tl.sqrt(var + eps)

    # Apply BN + AvgPool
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
            tl.store(out_ptr + out_offset, pool_result.to(out_ptr.dtype.element_ty))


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
        out = torch.empty((N, C, OH, OW), device=device, dtype=x.dtype)

        training = self.batch_norm.training

        grid = (N, C)
        _bn_avgpool_fused_kernel[grid](
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            out,
            N, C, H, W, OH, OW,
            self.kernel_size, self.stride,
            self.batch_norm.eps,
            training,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            BLOCK_N=1024,
        )
        return out
