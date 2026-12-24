import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, bias_ptr, out_ptr,
    batch_size, in_channels, out_channels, width, kernel_size,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    w_off = tl.arange(0, BLOCK_W)
    w_mask = w_off < (width - kernel_size + 1)
    # For each output position o, sum over ic and k:
    #   x[b, ic, o + k] * weight[oc, ic, k]
    # Load x slice for this batch: shape [in_channels, BLOCK_W + kernel_size - 1]
    # We need x[b, ic, o+k] for o in [0, out_width), k in [0, kernel_size)
    # So we need x columns [0, out_width + kernel_size - 1) = [0, width)
    x_cols = tl.arange(0, BLOCK_W)
    x_mask = x_cols < width
    # Load all in_channels rows: [in_channels, BLOCK_W]
    x_data = tl.load(x_ptr + b * in_channels * width + tl.arange(0, in_channels) * width + x_cols,
                     mask=x_mask[None, :], other=0.0)
    # Apply softplus: log(1 + exp(x))
    x_data = tl.log(1.0 + tl.exp(x_data))
    # weight[oc, ic, k]: shape [in_channels, kernel_size]
    k_off = tl.arange(0, kernel_size)
    w_data = tl.load(weight_ptr + oc * in_channels * kernel_size + tl.arange(0, in_channels) * kernel_size + k_off)
    # For each output position o, result = sum_ic sum_k x_data[ic, o+k] * w_data[ic, k]
    # x_data is [in_channels, BLOCK_W], we need x_data[ic, o+k]
    # Result for output o: sum over ic, k of x_data[ic, o+k] * w_data[ic, k]
    # Compute via: for each k, shift x_data by k and multiply by w_data[:, k]
    # result[o] = sum_k sum_ic x_data[ic, o+k] * w_data[ic, k]
    # = sum_k (x_data * w_data[:, k])[sum over ic][:, o+k] ... not quite
    # Let's do it differently: result[o] = sum_ic sum_k x_data[ic, o+k] * w_data[ic, k]
    # For a fixed k: sum_ic x_data[ic, o+k] * w_data[ic, k]
    # This is like a dot product along ic for each shifted position
    # Since in_channels is small (3), let's just loop over k
    result = tl.zeros((BLOCK_W,), dtype=x_data.dtype)
    for k in tl.range(0, kernel_size):
        # x_data[:, o+k] for o in range(BLOCK_W) -> need columns o+k
        # x_data is [in_channels, BLOCK_W], column index o+k
        # Load x_data[:, k:k+BLOCK_W] which gives x_data[ic, o+k] for o in [0, BLOCK_W)
        # But we only have BLOCK_W columns, and o+k can go up to BLOCK_W-1+kernel_size-1
        # Since width = BLOCK_W (256), and out_width = width - kernel_size + 1 = 254
        # o+k max = 253 + 2 = 255 < 256 = BLOCK_W, so we're fine
        shifted = tl.load(x_ptr + b * in_channels * width + tl.arange(0, in_channels) * width + w_off + k,
                          mask=w_mask[None, :], other=0.0)
        shifted = tl.log(1.0 + tl.exp(shifted))
        # shifted is [in_channels, BLOCK_W], w_data[:, k] is [in_channels]
        wk = tl.load(weight_ptr + oc * in_channels * kernel_size + tl.arange(0, in_channels) * kernel_size + k)
        result += tl.sum(shifted * wk[:, None], axis=0)
    # Add conv bias and model bias
    conv_b = tl.load(conv_bias_ptr + oc)
    model_b = tl.load(bias_ptr + oc)
    result = result + conv_b + model_b
    tl.store(out_ptr + b * out_channels * (width - kernel_size + 1) + oc * (width - kernel_size + 1) + w_off,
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
            batch_size, self.in_channels, self.out_channels, width, self.kernel_size,
            BLOCK_W=BLOCK_W,
        )
        return out
