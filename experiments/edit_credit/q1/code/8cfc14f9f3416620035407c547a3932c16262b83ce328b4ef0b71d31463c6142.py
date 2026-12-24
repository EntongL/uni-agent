import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L, K, L_out,
    BLOCK_IC: tl.constexpr,
):
    pid_t = tl.program_id(0)   # over L_out
    pid_co = tl.program_id(1)  # over C_out
    pid_b = tl.program_id(2)   # over B

    ic = tl.arange(0, BLOCK_IC)
    # accumulate vector over IC block, reduce at end
    accv = tl.zeros((BLOCK_IC,), dtype=x_ptr.dtype.element_ty)

    for k in tl.range(0, K):
        # load x[b, ic, t+k] for all ic in block (full C_in == BLOCK_IC assumed multiple)
        xpos = (pid_b * C_in + ic) * L + (pid_t + k)
        x_mask = (ic < C_in)
        x_vals = tl.load(x_ptr + xpos, mask=x_mask, other=0.0)  # (BLOCK_IC,)
        wpos = (pid_co * C_in + ic) * K + k
        w_vals = tl.load(w_ptr + wpos, mask=x_mask, other=0.0)  # (BLOCK_IC,)
        accv += x_vals * w_vals

    total = tl.sum(accv)  # scalar
    bval = tl.load(b_ptr + pid_co)
    total = total + bval
    # ReLU
    total = tl.maximum(total, 0.0)

    opos = (pid_b * C_out + pid_co) * L_out + pid_t
    tl.store(out_ptr + opos, total)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_shape = bias_shape
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1

        x = x.contiguous()
        w = self.conv1d_weights.contiguous()
        b = self.conv1d_bias.contiguous()

        out = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)

        # next power of 2 >= C_in, at least 1
        BLOCK_IC = max(triton.next_power_of_2(C_in), 1)
        grid = (L_out, C_out, B)
        _conv1d_relu_kernel[grid](
            x, w, b, out,
            B, C_in, C_out, L, K, L_out,
            BLOCK_IC=BLOCK_IC,
        )
        return out
