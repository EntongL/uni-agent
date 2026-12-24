import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _softmax_over_channels_kernel(
    conv_ptr, out_ptr,
    C_out, W_out,
    BLOCK_C: tl.constexpr,
):
    """Softmax along channel dim (dim=1) for tensor of shape (B, C_out, W_out).
    Each program handles one (b, w) position across all channels."""
    pid_b = tl.program_id(0)
    pid_w = tl.program_id(1)

    c_offsets = tl.arange(0, BLOCK_C)
    c_mask = c_offsets < C_out

    # Load conv_result[b, :, w] -> shape (BLOCK_C,)
    base_idx = pid_b * C_out * W_out + pid_w
    vals = tl.load(conv_ptr + base_idx + c_offsets * W_out, mask=c_mask, other=float('-inf'))

    # Softmax
    max_val = tl.max(vals, axis=0)
    exp_vals = tl.exp(vals - max_val)
    exp_vals = tl.where(c_mask, exp_vals, 0.0)
    sum_exp = tl.sum(exp_vals, axis=0)
    result = exp_vals / sum_exp

    # Store
    tl.store(out_ptr + base_idx + c_offsets * W_out, result, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.softmax = nn.Softmax(dim=1)
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._dilation = dilation

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self._out_channels
        K = self._kernel_size
        stride = self._stride
        padding = self._padding
        dilation = self._dilation
        effective_K = (K - 1) * dilation + 1
        W_out = (W + 2 * padding - effective_K) // stride + 1

        # Conv1d using F.conv1d (matches NPU hardware numerics)
        conv_result = F.conv1d(x, self.conv1d.weight, self.conv1d.bias,
                               stride=stride, padding=padding, dilation=dilation)

        # Triton kernel for softmax along dim=1
        out = torch.empty((B, C_out, W_out), device=x.device, dtype=x.dtype)
        BLOCK_C = triton.next_power_of_2(C_out)
        grid = (B, W_out)
        _softmax_over_channels_kernel[grid](conv_result, out, C_out, W_out, BLOCK_C=BLOCK_C)
        return out
