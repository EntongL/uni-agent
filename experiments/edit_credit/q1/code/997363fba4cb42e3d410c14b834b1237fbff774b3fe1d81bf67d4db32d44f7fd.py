import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_forward_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L_in, L_out,
    K, pad, stride, dilation, has_bias,
    BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_b = tl.program_id(2)

    c0 = pid_c * BLOCK_C
    l0 = pid_l * BLOCK_L

    for dc in range(BLOCK_C):
        c = c0 + dc
        for dl in range(BLOCK_L):
            l = l0 + dl
            if l < L_out:
                acc = 0.0
                if has_bias:
                    acc = tl.load(b_ptr + c)
                for i in range(C_in):
                    for j in range(K):
                        l_in = l * stride - pad + j * dilation
                        if (l_in >= 0) and (l_in < L_in):
                            xv = tl.load(x_ptr + pid_b * (C_in * L_in) + i * L_in + l_in)
                            wv = tl.load(w_ptr + c * K + i * K + j)
                            acc += xv * wv
                tl.store(out_ptr + pid_b * (C_out * L_out) + c * L_out + l, acc)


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

        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C_in, L_in = x.shape
        C_out, K = self.out_channels, self.kernel_size
        L_out = (L_in + 2 * self.padding - self.dilation * (K - 1) - 1) // self.stride + 1

        out = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_C = 32
        BLOCK_L = 8
        grid = (triton.cdiv(C_out, BLOCK_C), triton.cdiv(L_out, BLOCK_L), B)

        _conv1d_forward_kernel[grid](
            x, self.weight, self.bias, out,
            B, C_in, C_out, L_in, L_out,
            K, self.padding, self.stride, self.dilation, self.has_bias,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
        )
        return out
