import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, C_in, C_out, L, L_out,
    C_IN: tl.constexpr, K: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)

    base_in = pid_b * C_in
    base_out = pid_b * C_out + pid_oc

    biasv = tl.load(bias_ptr + pid_oc).to(tl.float64)

    l0 = 0
    while l0 < L_out:
        offs_l = l0 + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L_out

        acc = tl.zeros((BLOCK_L,), dtype=tl.float64)
        for ic in tl.static_range(C_IN):
            for k in tl.static_range(K):
                offs_x = (l0 + k) + tl.arange(0, BLOCK_L)
                x_mask = (offs_x < L) & (mask_l)
                xv = tl.load(x_ptr + (base_in + ic) * L + offs_x, mask=x_mask, other=0.0).to(tl.float64)
                wv = tl.load(w_ptr + (pid_oc * C_in + ic) * K + k).to(tl.float64)
                acc += xv * wv

        acc += biasv
        ge_mask = acc >= 0.0

        out_offs = base_out * L_out + offs_l
        tl.store(out_ptr + out_offs, ge_mask, mask=mask_l)

        l0 += BLOCK_L


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d_weights = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv1d_bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1
        out = torch.empty((B, C_out, L_out), device=x.device, dtype=torch.bool)

        BLOCK_L = 32
        grid = (B, C_out)
        _conv1d_ge_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            B, C_in, C_out, L, L_out,
            C_IN=C_in, K=K,
            BLOCK_L=BLOCK_L,
        )
        return out
