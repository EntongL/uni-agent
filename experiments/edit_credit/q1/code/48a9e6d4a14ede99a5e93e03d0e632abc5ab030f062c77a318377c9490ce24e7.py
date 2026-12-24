import torch
import torch.nn as nn

import triton
import triton.language as tl


# conv1d (groups=1, forward) as a Triton operator for the KernelGYM NPU (Ascend910)
# triton backend.
#
# Each output element is the direct conv1d sum
#   out[b, oc, lo] = bias[oc] + sum_{ci,k} w[oc, ci, k] * x[b, ci, lo*stride + k*dilation - padding]
# accumulated in float32 with an out-of-range zero guard.  BLOCK_C / BLOCK_L are
# tl.constexpr compile-time constants so tl.arange receives constexpr arguments and
# the kernel compiles (the prior Triton submission failed at JIT compile because the
# block sizes were passed as runtime values).  The whole operator stays in Triton
# (no torch.conv* / F.conv*); PyTorch is used only to allocate and return the output.
@triton.jit
def _conv1d_forward_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_out, L_in, L_out, pad, stride, dilation, has_bias,
    C_in, K,
    BLOCK_C: tl.constexpr, BLOCK_L: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_b = tl.program_id(2)

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)

    out_acc = tl.zeros((BLOCK_C, BLOCK_L), dtype=tl.float32)
    for i in tl.static_range(C_in):
        for j in tl.static_range(K):
            l_in = l_offs * stride + (j * dilation) - pad
            valid = (l_in >= 0) & (l_in < L_in)
            addr = pid_b * C_in * L_in + i * L_in + l_in
            xv = tl.load(x_ptr + addr, mask=valid, other=0.0)
            wv = tl.load(w_ptr + (c_offs * C_in + i) * K + j)
            out_acc += tl.broadcast_to(xv[None, :], (BLOCK_C, BLOCK_L)) * tl.broadcast_to(wv[:, None], (BLOCK_C, BLOCK_L))

    if has_bias:
        bval = tl.load(b_ptr + c_offs)
        out_acc += bval[:, None]

    oidx = (pid_b * C_out + c_offs[:, None]) * L_out + l_offs[None, :]
    ovalid = (c_offs < C_out)[:, None] & (l_offs < L_out)[None, :]
    oaddr = oidx.to(tl.int64)
    tl.store(out_ptr + oaddr, out_acc, mask=ovalid)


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
        C_out = self.out_channels
        K = self.kernel_size
        stride = self.stride
        pad = self.padding
        dilation = self.dilation

        L_out = (L_in + 2 * pad - dilation * (K - 1) - 1) // stride + 1
        out = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_C = 32
        BLOCK_L = 32
        grid = (triton.cdiv(C_out, BLOCK_C), triton.cdiv(L_out, BLOCK_L), B)
        _conv1d_forward_kernel[grid](
            x, self.weight, self.bias, out,
            B, C_out, L_in, L_out, pad, stride, dilation, self.has_bias,
            C_in, K,
            BLOCK_C=BLOCK_C, BLOCK_L=BLOCK_L,
        )
        return out
