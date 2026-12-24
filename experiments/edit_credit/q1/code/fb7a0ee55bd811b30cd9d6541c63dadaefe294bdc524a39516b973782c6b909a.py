import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_softmax_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, K, W_padded, W_out,
    stride, padding, dilation,
    BLOCK_C_OUT: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_ow = tl.program_id(1)

    # Actual input position for output position pid_ow
    # out[ow] corresponds to input starting at: ow * stride - padding
    in_start = pid_ow * stride - padding

    oc_offsets = tl.arange(0, BLOCK_C_OUT)
    oc_mask = oc_offsets < C_out

    # Load bias: (BLOCK_C_OUT,)
    bias = tl.load(b_ptr + oc_offsets, mask=oc_mask, other=0.0)

    # Accumulator: (BLOCK_C_OUT,)
    acc = tl.zeros((BLOCK_C_OUT,), dtype=x_ptr.dtype.element_ty)

    # Loop over input channels and kernel positions
    for ic in tl.range(0, C_in):
        for k in tl.range(0, K):
            in_pos = in_start + k * dilation
            # x[b, ic, in_pos] scalar - need to check bounds
            x_mask = (in_pos >= 0) & (in_pos < W_padded)
            x_val = tl.load(x_ptr + pid_b * C_in * W_padded + ic * W_padded + in_pos, mask=x_mask, other=0.0)
            # weight[oc, ic, k]: shape (BLOCK_C_OUT,)
            # weight shape (C_out, C_in, K), index: oc * C_in * K + ic * K + k
            w_val = tl.load(w_ptr + (oc_offsets * C_in + ic) * K + k, mask=oc_mask, other=0.0)
            acc += x_val * w_val

    acc += bias

    # Softmax over C_out dimension
    max_val = tl.max(acc, axis=0)
    exp_acc = tl.exp(acc - max_val)
    sum_exp = tl.sum(exp_acc, axis=0)
    softmax_acc = exp_acc / sum_exp

    # Store: out[b, oc, ow]
    out_ptrs = out_ptr + pid_b * C_out * W_out + oc_offsets * W_out + pid_ow
    tl.store(out_ptrs, softmax_acc, mask=oc_mask)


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

        # Pad input if needed
        if padding > 0:
            x_padded = F.pad(x, (padding, padding))
            W_padded = W + 2 * padding
        else:
            x_padded = x
            W_padded = W

        out = torch.empty((B, C_out, W_out), device=x.device, dtype=x.dtype)

        BLOCK_C_OUT = triton.next_power_of_2(C_out)

        grid = (B, W_out)
        _conv1d_softmax_kernel[grid](
            x_padded, self.conv1d.weight, self.conv1d.bias, out,
            B, C_in, C_out, K, W_padded, W_out,
            stride, padding, dilation,
            BLOCK_C_OUT=BLOCK_C_OUT,
        )
        return out
