import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_softmax_fused_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    batch_size, in_channels, out_channels, kernel_size,
    in_width, out_width,
    stride_val, padding_val, dilation_val,
    BLOCK_OC: tl.constexpr,
    IC: tl.constexpr,
    K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_t = tl.program_id(1)

    oc_offsets = tl.arange(0, BLOCK_OC)
    oc_mask = oc_offsets < out_channels

    # Load bias first, cast to float64 for precision
    bias_f64 = tl.load(b_ptr + oc_offsets, mask=oc_mask, other=0.0).to(tl.float64)  # (BLOCK_OC,)

    # Initialize accumulator in float64
    acc = tl.zeros((BLOCK_OC,), dtype=tl.float64)

    # Loop over ic (unrolled since IC is small constexpr)
    for ic in tl.static_range(IC):
        # Load x[n, ic, in_pos] for all k positions
        k_offsets = tl.arange(0, K)
        in_pos = pid_t * stride_val - padding_val + k_offsets * dilation_val
        in_pos_valid = (in_pos >= 0) & (in_pos < in_width) & (k_offsets < kernel_size)

        # Load x values: (K,), cast to float64
        x_vals = tl.load(
            x_ptr + pid_n * in_channels * in_width + ic * in_width + in_pos,
            mask=in_pos_valid, other=0.0
        ).to(tl.float64)  # (K,)

        # Load w[oc, ic, k] for all oc, k: (BLOCK_OC, K), cast to float64
        w_ptrs = w_ptr + oc_offsets[:, None] * in_channels * kernel_size + ic * kernel_size + k_offsets[None, :]
        w_mask = oc_mask[:, None] & (k_offsets[None, :] < kernel_size)
        w_vals = tl.load(w_ptrs, mask=w_mask, other=0.0).to(tl.float64)  # (BLOCK_OC, K)

        # Multiply and sum over k in float64: (BLOCK_OC,)
        prod = w_vals * x_vals[None, :]  # (BLOCK_OC, K)
        acc += tl.sum(prod, axis=1).to(tl.float64)  # (BLOCK_OC,)

    conv_out = acc + bias_f64  # (BLOCK_OC,) in float64

    # Cast back to float32 for softmax (matching PyTorch which does softmax in float32)
    conv_out_f32 = conv_out.to(tl.float32)

    # Softmax over oc dimension in float32
    conv_out_masked = tl.where(oc_mask, conv_out_f32, float('-inf'))
    max_val = tl.max(conv_out_masked, axis=0)
    exp_vals = tl.exp(conv_out_f32 - max_val)
    exp_vals = tl.where(oc_mask, exp_vals, 0.0)
    sum_exp = tl.sum(exp_vals, axis=0)
    softmax_vals = exp_vals / sum_exp

    # Store output: out[n, oc, t]
    out_ptrs = out_ptr + pid_n * out_channels * out_width + oc_offsets * out_width + pid_t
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
        stride_val = self.stride
        padding_val = self.padding
        dilation_val = self.dilation
        out_width = (in_width + 2 * padding_val - dilation_val * (kernel_size - 1) - 1) // stride_val + 1

        w = self.conv1d.weight.detach()
        b = self.conv1d.bias.detach()

        out = torch.empty((batch_size, out_channels, out_width), device=x.device, dtype=x.dtype)

        BLOCK_OC = triton.next_power_of_2(out_channels)
        IC = in_channels  # exact value (3)
        K = triton.next_power_of_2(kernel_size)

        _conv1d_softmax_fused_kernel[(batch_size, out_width)](
            x, w, b, out,
            batch_size, in_channels, out_channels, kernel_size,
            in_width, out_width,
            stride_val, padding_val, dilation_val,
            BLOCK_OC=BLOCK_OC,
            IC=IC,
            K=K,
        )

        return out
