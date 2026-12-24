import torch
import torch.nn as nn
import triton
import triton.language as tl
import math


@triton.jit
def _conv1d_softmax_kernel(
    X_ptr, W_ptr, B_ptr, OUT_ptr,
    batch_size, in_channels, out_channels, kernel_size,
    input_width, output_width,
    stride_val, padding_val, dilation_val,
    BLOCK_OC: tl.constexpr,
    IK: tl.constexpr,  # next_power_of_2(in_channels * kernel_size)
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    oc_idx = tl.arange(0, BLOCK_OC)
    ik_idx = tl.arange(0, IK)

    oc_mask = oc_idx < out_channels
    # ik maps to (ic, k) where ic = ik // kernel_size, k = ik % kernel_size
    ik_ic = ik_idx // kernel_size
    ik_k = ik_idx % kernel_size
    ik_valid = (ik_ic < in_channels) & (ik_k < kernel_size)

    # For each ik, compute input position
    # in_pos = pid_t * stride_val + ik_k * dilation_val - padding_val
    # But ik_k varies per ik element, so we need per-element positions
    in_pos_ik = pid_t * stride_val + ik_k * dilation_val - padding_val
    pos_valid_ik = (in_pos_ik >= 0) & (in_pos_ik < input_width) & ik_valid

    # Load input values: X[pid_b, ik_ic, in_pos_ik] for each ik
    # X_ptr + pid_b * in_channels * input_width + ik_ic * input_width + in_pos_ik
    x_ik = tl.load(
        X_ptr + pid_b * in_channels * input_width + ik_ic * input_width + in_pos_ik,
        mask=pos_valid_ik, other=0.0
    )  # shape (IK,)

    # Load weights: W[oc, ik_ic, ik_k] for all oc, ik
    # W is (out_channels, in_channels, kernel_size), W[oc, ic, k] at offset oc*in_channels*kernel_size + ic*kernel_size + k
    # For each (oc, ik): offset = oc * in_channels * kernel_size + ik_ic * kernel_size + ik_k
    w_offsets = oc_idx[:, None] * in_channels * kernel_size + ik_ic[None, :] * kernel_size + ik_k[None, :]
    w_mask = oc_mask[:, None] & ik_valid[None, :]
    W_tile = tl.load(W_ptr + w_offsets, mask=w_mask, other=0.0)  # shape (BLOCK_OC, IK)

    # Compute conv: acc[oc] = sum_ik(W_tile[oc, ik] * x_ik[ik])
    # Multiply element-wise then reduce over IK axis
    products = W_tile * x_ik[None, :]  # (BLOCK_OC, IK)
    acc = tl.sum(products, axis=1)  # (BLOCK_OC,)

    # Load and add bias
    bias = tl.load(B_ptr + oc_idx, mask=oc_mask, other=0.0)
    acc += bias

    # Softmax over oc dimension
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
        self.has_bias = bias
        w_shape = (out_channels, in_channels, kernel_size)
        self.weight = nn.Parameter(torch.empty(w_shape))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = in_channels * kernel_size
        bound = 1 / math.sqrt(fan_in)
        if bias:
            self.bias_param = nn.Parameter(torch.empty(out_channels))
            nn.init.uniform_(self.bias_param, -bound, bound)
        else:
            self.bias_param = nn.Parameter(torch.zeros(out_channels))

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
        IK = triton.next_power_of_2(in_channels * kernel_size)

        grid = (batch_size, output_width)
        _conv1d_softmax_kernel[grid](
            x, self.weight, self.bias_param, OUT,
            batch_size, in_channels, out_channels, kernel_size,
            input_width, output_width,
            stride, padding, dilation,
            BLOCK_OC=BLOCK_OC,
            IK=IK,
        )
        return OUT
