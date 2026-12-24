import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_softmax_fused_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels, kernel_size,
    in_width, out_width,
    stride, padding, dilation,
    BLOCK_OC: tl.constexpr,
    BLOCK_IC: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_t = tl.program_id(1)

    # For output position t, input positions are: t*stride - padding + k*dilation for k in [0, kernel_size)
    # Load weight block: (BLOCK_OC, BLOCK_IC, BLOCK_K)
    oc_offsets = tl.arange(0, BLOCK_OC)
    ic_offsets = tl.arange(0, BLOCK_IC)
    k_offsets = tl.arange(0, BLOCK_K)

    oc_mask = oc_offsets < out_channels
    ic_mask = ic_offsets < in_channels
    k_mask = k_offsets < kernel_size

    # w shape: (out_channels, in_channels, kernel_size)
    w_ptrs = w_ptr + oc_offsets[:, None, None] * in_channels * kernel_size \
                 + ic_offsets[None, :, None] * kernel_size \
                 + k_offsets[None, None, :]
    w_mask = oc_mask[:, None, None] & ic_mask[None, :, None] & k_mask[None, None, :]
    w_block = tl.load(w_ptrs, mask=w_mask, other=0.0)  # (BLOCK_OC, BLOCK_IC, BLOCK_K)

    # For each k, input position = pid_t * stride - padding + k * dilation
    # x shape: (batch, in_channels, in_width)
    # x[n, ic, in_pos] where in_pos = pid_t * stride - padding + k * dilation

    # Compute input positions for each k
    in_pos = pid_t * stride - padding + k_offsets * dilation  # (BLOCK_K,)
    in_pos_valid = (in_pos >= 0) & (in_pos < in_width)  # (BLOCK_K,)

    # Load x patch: for each ic and k, x[n, ic, in_pos[k]]
    # x_ptrs: (BLOCK_IC, BLOCK_K)
    x_ptrs = x_ptr + pid_n * in_channels * in_width \
             + ic_offsets[:, None] * in_width \
             + in_pos[None, :]
    x_mask = ic_mask[:, None] & in_pos_valid[None, :]
    x_patch = tl.load(x_ptrs, mask=x_mask, other=0.0)  # (BLOCK_IC, BLOCK_K)

    # conv_out[oc] = sum(ic, k) w[oc, ic, k] * x_patch[ic, k]
    # w_block: (BLOCK_OC, BLOCK_IC, BLOCK_K), x_patch: (BLOCK_IC, BLOCK_K)
    # Multiply and sum over ic, k
    prod = w_block * x_patch[None, :, :]  # (BLOCK_OC, BLOCK_IC, BLOCK_K)
    conv_out = tl.sum(prod, axis=1)  # (BLOCK_OC, BLOCK_K)
    conv_out = tl.sum(conv_out, axis=1)  # (BLOCK_OC,)

    # Add bias
    bias_ptrs = b_ptr + oc_offsets
    bias = tl.load(bias_ptrs, mask=oc_mask, other=0.0)  # (BLOCK_OC,)
    conv_out = conv_out + bias

    # Now do softmax over oc dimension (all BLOCK_OC at once since BLOCK_OC >= out_channels)
    # Set invalid oc to -inf
    conv_out_masked = tl.where(oc_mask, conv_out, float('-inf'))
    max_val = tl.max(conv_out_masked, axis=0)
    exp_vals = tl.exp(conv_out_masked - max_val)
    exp_vals = tl.where(oc_mask, exp_vals, 0.0)
    sum_exp = tl.sum(exp_vals, axis=0)
    softmax_vals = exp_vals / sum_exp

    # Store output: out[n, oc, t]
    out_ptrs = out_ptr + pid_n * out_channels * out_width \
               + oc_offsets * out_width \
               + pid_t
    tl.store(out_ptrs, softmax_vals, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.has_bias = bias
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = x.contiguous()
        batch_size, in_channels, in_width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation
        out_width = (in_width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        w = self.conv1d.weight.detach()
        b = self.conv1d.bias.detach()

        out = torch.empty((batch_size, out_channels, out_width), device=x.device, dtype=x.dtype)

        BLOCK_OC = triton.next_power_of_2(out_channels)
        BLOCK_IC = triton.next_power_of_2(in_channels)
        BLOCK_K = triton.next_power_of_2(kernel_size)

        _conv1d_softmax_fused_kernel[(batch_size, out_width)](
            x, w, b, out,
            batch_size, in_channels, out_channels, kernel_size,
            in_width, out_width,
            stride, padding, dilation,
            BLOCK_OC=BLOCK_OC,
            BLOCK_IC=BLOCK_IC,
            BLOCK_K=BLOCK_K,
        )

        return out
