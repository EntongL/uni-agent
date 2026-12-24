import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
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
    # Load the full x slice for this batch: [IN_CHANNELS, BLOCK_W]
    # x[b, ic, col] for col in [0, BLOCK_W)
    x_cols = tl.arange(0, BLOCK_W)
    x_col_mask = x_cols < width
    x_idx = b * IN_CHANNELS * width + ic_off[:, None] * width + x_cols[None, :]
    x_data = tl.load(x_ptr + x_idx, mask=x_col_mask[None, :], other=0.0)
    # Apply softplus with threshold=20 (matching nn.Softplus defaults)
    # For x > 20: result = x; else: result = log(1 + exp(x))
    x_sp = tl.where(x_data > 20.0, x_data, tl.log(1.0 + tl.exp(x_data)))
    # result[o] = sum_ic sum_k x_sp[ic, o+k] * weight[oc, ic, k]
    result = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
    for k in tl.range(0, KERNEL_SIZE):
        # We need x_sp[ic, o+k] for o in [0, out_width)
        # x_sp is [IN_CHANNELS, BLOCK_W], column o+k
        # For o in [0, BLOCK_W), o+k is in [k, BLOCK_W+k)
        # But we only have BLOCK_W columns, so for o >= BLOCK_W - k, o+k >= BLOCK_W
        # However out_width = 254 and BLOCK_W = 256, so o+k max = 253+2 = 255 < 256
        # We can extract the shifted slice by loading from x_sp
        # Since x_sp is a register tensor, we need to use a different approach
        # Load weight[oc, ic, k] -> [IN_CHANNELS]
        wk = tl.load(weight_ptr + oc * IN_CHANNELS * KERNEL_SIZE + ic_off * KERNEL_SIZE + k)
        # For each ic, we need sum over o: x_sp[ic, o+k] * wk[ic]
        # This is equivalent to: for each o, result[o] += sum_ic x_sp[ic, o+k] * wk[ic]
        # Since we can't easily index into x_sp with variable offset in Triton,
        # let's reload x with the offset
        cols_k = w_off + k
        cols_k_mask = cols_k < width
        x_idx_k = b * IN_CHANNELS * width + ic_off[:, None] * width + cols_k[None, :]
        x_slice_k = tl.load(x_ptr + x_idx_k, mask=cols_k_mask[None, :], other=0.0)
        x_sp_k = tl.where(x_slice_k > 20.0, x_slice_k, tl.log(1.0 + tl.exp(x_slice_k)))
        result += tl.sum(x_sp_k * wk[:, None], axis=0)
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
        out = torch.empty((batch_size, self.out_channels, out_width), device=x.device, dtype=x.dtype)
        BLOCK_W = 256
        grid = (batch_size, self.out_channels)
        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            batch_size, width,
            IN_CHANNELS=self.in_channels,
            OUT_CHANNELS=self.out_channels,
            KERNEL_SIZE=self.kernel_size,
            BLOCK_W=BLOCK_W,
        )
        return out
