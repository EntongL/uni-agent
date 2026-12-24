import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_forward_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L, K,
    pad, stride, dilation, has_bias,
    BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_b = tl.program_id(2)

    C_in_c = C_in.to(tl.constexpr)
    K_c = K.to(tl.constexpr)

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)

    out_acc = tl.zeros((BLOCK_C, BLOCK_L), dtype=tl.float32)
    for i in tl.static_range(C_in_c):
        for j in tl.static_range(K_c):
            l_in = (pid_l * BLOCK_L + l_offs) * stride - pad + j * dilation
            valid = (l_in >= 0) & (l_in < L)
            addr = x_ptr + pid_b * (C_in * L) + i * L + l_in
            xv = tl.load(addr, mask=valid, other=0.0)
            wv = tl.load(w_ptr + c_offs * K + i * K + j)
            out_acc += xv[None, :] * wv[:, None]

    if has_bias:
        bval = tl.load(b_ptr + c_offs)
        out_acc += bval[:, None]

    oaddr = out_ptr + pid_b * (C_out * L) + c_offs[:, None] * L + (pid_l * BLOCK_L + l_offs)[None, :]
    tl.store(oaddr, out_acc)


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
        B, C_in, L = x.shape
        C_out, K = self.out_channels, self.kernel_size
        out_L = (L + 2 * self.padding - self.dilation * (K - 1) - 1) // self.stride + 1

        out = torch.empty((B, C_out, out_L), device=x.device, dtype=x.dtype)

        BLOCK_C = 16
        BLOCK_L = 16
        grid = (triton.cdiv(C_out, BLOCK_C), triton.cdiv(out_L, BLOCK_L), B)

        _conv1d_forward_kernel[grid](
            x, self.weight, self.bias, out,
            B, C_in, C_out, L, K,
            self.padding, self.stride, self.dilation, self.has_bias,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
        )
        return out
