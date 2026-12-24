import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_scalar_ic(
    X, W, B, Out,
    N, C_in, C_out, L, L_out,
    BLOCK_T: tl.constexpr,
):
    # Grid: (N * C_out,)
    # For each (n, oc), loop over time tiles, and for each tile,
    # loop over each ic and each k individually (1D loads only)
    pid_nc = tl.program_id(0)
    pid_n = pid_nc // C_out
    pid_oc = pid_nc % C_out

    for t_tile_start in range(0, L_out, BLOCK_T):
        t_offsets = t_tile_start + tl.arange(0, BLOCK_T)
        t_mask = t_offsets < L_out

        acc = tl.zeros((BLOCK_T,), dtype=X.dtype.element_ty)

        # Loop over each input channel individually
        for ic in range(0, C_in):
            # Load weight row for this oc, ic: w[oc, ic, 0], w[oc, ic, 1], w[oc, ic, 2]
            w_base = W + pid_oc * C_in * 3 + ic * 3
            w0 = tl.load(w_base + 0)
            w1 = tl.load(w_base + 1)
            w2 = tl.load(w_base + 2)

            # Load x[n, ic, t] for t in t_offsets
            x_base = X + pid_n * C_in * L + ic * L
            x0 = tl.load(x_base + t_offsets, mask=t_offsets < L, other=0.0)
            x1 = tl.load(x_base + t_offsets + 1, mask=(t_offsets + 1) < L, other=0.0)
            x2 = tl.load(x_base + t_offsets + 2, mask=(t_offsets + 2) < L, other=0.0)

            acc += x0 * w0 + x1 * w1 + x2 * w2

        b_val = tl.load(B + pid_oc)
        acc += b_val

        result = acc >= 0.0

        out_ptrs = Out + pid_n * C_out * L_out + pid_oc * L_out + t_offsets
        tl.store(out_ptrs, result, mask=t_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1

        out = torch.empty((N, C_out, L_out), device=x.device, dtype=torch.bool)

        BLOCK_T = 64

        grid = (N * C_out,)
        _conv1d_ge_scalar_ic[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            N, C_in, C_out, L, L_out,
            BLOCK_T=BLOCK_T,
        )
        return out
