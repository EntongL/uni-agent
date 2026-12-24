import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_avgpool_fused_kernel(
    x_ptr, weight_ptr, bias_ptr,
    mean_ptr, rstd_ptr,
    out_ptr,
    N, C, H, W, OH, OW,
    kernel_size, stride,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    weight = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)
    mean = tl.load(mean_ptr + c)
    rstd = tl.load(rstd_ptr + c)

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

        # Compute BN stats exactly as PyTorch does
        if self.batch_norm.training:
            # PyTorch uses biased variance (unbiased=False) for normalization
            mean = x.mean(dim=(0, 2, 3))
            var = x.var(dim=(0, 2, 3), unbiased=False)
            rstd = torch.rsqrt(var + self.batch_norm.eps)
        else:
            mean = self.batch_norm.running_mean
            rstd = torch.rsqrt(self.batch_norm.running_var + self.batch_norm.eps)

        grid = (N, C)
        _bn_avgpool_fused_kernel[grid](
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            mean,
            rstd,
            out,
            N, C, H, W, OH, OW,
            self.kernel_size, self.stride,
        )
        return out
