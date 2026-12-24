import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_softmax_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    batch_size, in_channels, out_channels, kernel_size,
    input_width, output_width,
    BLOCK_OC: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    # oc indices: 0..out_channels-1
    oc_idx = tl.arange(0, BLOCK_OC)
    oc_mask = oc_idx < out_channels

    # Load bias: shape (BLOCK_OC,)
    bias = tl.load(B_ptr + oc_idx, mask=oc_mask, other=0.0)

    # Accumulator for conv output: shape (BLOCK_OC,)
    acc = tl.zeros((BLOCK_OC,), dtype=X_ptr.dtype.element_ty) + bias

    # Loop over in_channels and kernel_size
    for ic in range(in_channels):
        for k in range(kernel_size):
            # input position: pid_t + k (padding=0, dilation=1)
            in_pos = pid_t + k
            in_mask = (in_pos < input_width) & (oc_mask)
            # Load weight[oc, ic, k] for all oc: shape (BLOCK_OC,)
            w_val = tl.load(W_ptr + oc_idx * in_channels * kernel_size + ic * kernel_size + k,
                            mask=oc_mask, other=0.0)
            # Load input[pid_b, ic, in_pos]: scalar
            x_val = tl.load(X_ptr + pid_b * in_channels * input_width + ic * input_width + in_pos,
                            mask=(in_pos < input_width), other=0.0)
            acc += w_val * x_val

    # Softmax over oc dimension (BLOCK_OC)
    acc_masked = tl.where(oc_mask, acc, float('-inf'))
    max_val = tl.max(acc_masked, axis=0)
    exp_val = tl.exp(acc - max_val)
    exp_val = tl.where(oc_mask, exp_val, 0.0)
    sum_exp = tl.sum(exp_val, axis=0)
    result = exp_val / sum_exp

    # Store output: OUT[pid_b, oc, pid_t]
    out_ptr = OUT_ptr + pid_b * out_channels * output_width + pid_t
    tl.store(out_ptr + oc_idx * output_width, result, mask=oc_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias
        # Initialize weights like nn.Conv1d
        import math
        w_shape = (out_channels, in_channels, kernel_size)
        self.weight = nn.Parameter(torch.empty(w_shape))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = in_channels * kernel_size
        bound = 1 / math.sqrt(fan_in)
        if bias:
            self.bias_param = nn.Parameter(torch.empty(out_channels))
            nn.init.uniform_(self.bias_param, -bound, bound)
        else:
            self.bias_param = None

    def forward(self, x):
        batch_size, in_channels, input_width = x.shape
        out_channels = self.out_channels
        kernel_size = self.kernel_size
        stride = self.stride
        padding = self.padding
        dilation = self.dilation

        output_width = (input_width + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        OUT = torch.empty((batch_size, out_channels, output_width), dtype=x.dtype, device=x.device)

        BLOCK_OC = triton.next_power_of_2(out_channels)

        grid = (batch_size, output_width)
        _conv1d_softmax_kernel[grid](
            x, self.weight, self.bias_param, OUT,
            batch_size, in_channels, out_channels, kernel_size,
            input_width, output_width,
            BLOCK_OC=BLOCK_OC,
        )
        return OUT
