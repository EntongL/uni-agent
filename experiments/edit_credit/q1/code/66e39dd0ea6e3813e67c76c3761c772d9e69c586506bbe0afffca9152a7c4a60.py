import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, L, C_out, K, L_out,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0)  # n * C_out + oc
    n = row // C_out
    oc = row % C_out

    # fp64 bias scalar
    bval = tl.load(b_ptr + oc).to(tl.float64)

    xbase = x_ptr + n * C_in * L
    obase = out_ptr + n * C_out * L_out + oc * L_out

    for t_start in tl.range(0, L_out, BLOCK_T):
        t_off = t_start + tl.arange(0, BLOCK_T)
        t_mask = t_off < L_out

        # accumulate in fp64 so NPU reassociation of the 192-term chain cannot
        # inflate divergence from the reference fp32 conv beyond its own rounding.
        acc = tl.zeros((BLOCK_T,), dtype=tl.float64)
        for ic in tl.range(0, C_in):
            for k in tl.range(0, K):
                xt = t_off + k
                xval = tl.load(xbase + ic * L + xt, mask=t_mask, other=0.0).to(tl.float64)
                wval = tl.load(w_ptr + oc * C_in * K + ic * K + k).to(tl.float64)
                acc += xval * wval

        acc += bval
        res = acc >= 0.0
        tl.store(obase + t_off, res, mask=t_mask)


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

        out = torch.empty((N, C_out, L_out), device=x.device, dtype=torch.bool)

        BLOCK_T = 32
        grid = (N * C_out,)
        _conv1d_ge_kernel[grid](
            x, w, b, out,
            N, C_in, L, C_out, K, L_out,
            BLOCK_T=BLOCK_T,
        )
        return out
