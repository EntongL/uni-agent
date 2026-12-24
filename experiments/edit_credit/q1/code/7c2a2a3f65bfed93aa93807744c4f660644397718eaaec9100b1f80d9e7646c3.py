import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, L, C_out, K, L_out,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0)  # n * C_out + oc
    n = row // C_out
    oc = row % C_out

    bval = tl.load(b_ptr + oc)

    xbase = x_ptr + n * C_in * L
    obase = out_ptr + n * C_out * L_out + oc * L_out

    for t_start in tl.range(0, L_out, BLOCK_T):
        t_off = t_start + tl.arange(0, BLOCK_T)
        t_mask = t_off < L_out

        acc = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)
        for ic in tl.range(0, C_in):
            for k in tl.range(0, K):
                xt = t_off + k
                xval = tl.load(xbase + ic * L + xt, mask=t_mask, other=0.0)
                wval = tl.load(w_ptr + oc * C_in * K + ic * K + k)
                acc += xval * wval

        acc += bval
        acc = tl.maximum(acc, 0.0)
        tl.store(obase + t_off, acc, mask=t_mask)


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
        N, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1

        x = x.contiguous()
        w = self.conv1d_weights.contiguous()
        b = self.conv1d_bias.contiguous()

        out = torch.empty((N, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_T = 64
        grid = (N * C_out,)
        _conv1d_relu_kernel[grid](
            x, w, b, out,
            N, C_in, L, C_out, K, L_out,
            BLOCK_T=BLOCK_T,
        )
        return out
