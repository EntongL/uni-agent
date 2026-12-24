import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_kernel(
    x_ptr, out_ptr,
    total_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total_elements
    x = tl.load(x_ptr + off, mask=mask, other=0.0)
    # softplus: log(1 + exp(x)), with threshold at 20
    result = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    tl.store(out_ptr + off, result, mask=mask)


@triton.jit
def _conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    batch_size, width,
    IN_CHANNELS: tl.constexpr,
    OUT_CHANNELS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    out_width = width - KERNEL_SIZE + 1
    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < out_width
    ic_off = tl.arange(0, IN_CHANNELS)

    result = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for k in tl.range(0, KERNEL_SIZE):
        cols_k = w_off + k
        cols_k_mask = cols_k < width
        x_idx_k = b * IN_CHANNELS * width + ic_off[:, None] * width + cols_k[None, :]
        x_k = tl.load(x_ptr + x_idx_k, mask=cols_k_mask[None, :], other=0.0)
        wk = tl.load(weight_ptr + oc * IN_CHANNELS * KERNEL_SIZE + ic_off * KERNEL_SIZE + k)
        result += tl.sum(x_k * wk[:, None], axis=0)

    conv_b = tl.load(conv_bias_ptr + oc)
    model_b = tl.load(bias_ptr + oc)
    result = result + conv_b + model_b
    tl.store(out_ptr + b * OUT_CHANNELS * out_width + oc * out_width + w_off,
             result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        batch_size = x.shape[0]
        width = x.shape[2]
        out_width = width - self.kernel_size + 1
        # Step 1: Compute softplus
        sp_out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SP = 1024
        grid_sp = ((total + BLOCK_SP - 1) // BLOCK_SP,)
        _softplus_kernel[grid_sp](x, sp_out, total, BLOCK=BLOCK_SP)
        # Step 2: Conv1d + bias
        out = torch.empty((batch_size, self.out_channels, out_width), device=x.device, dtype=x.dtype)
        BLOCK_W = 256
        grid = (batch_size, self.out_channels)
        _conv1d_kernel[grid](
            sp_out, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            batch_size, width,
            IN_CHANNELS=self.in_channels,
            OUT_CHANNELS=self.out_channels,
            KERNEL_SIZE=self.kernel_size,
            BLOCK_W=BLOCK_W,
        )
        return out
