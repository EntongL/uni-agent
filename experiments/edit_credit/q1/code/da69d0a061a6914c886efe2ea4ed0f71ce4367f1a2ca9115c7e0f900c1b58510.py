import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_kernel(
    x_ptr, w_ptr, bias_ptr, out_ptr,
    B, C_in, C_out, L, L_out,
    C_IN: tl.constexpr, K: tl.constexpr,
    M: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)

    b_base = pid_b * C_in * L
    oc_wbase = pid_oc * C_in * K
    out_base = (pid_b * C_out + pid_oc) * L_out

    offs_m = tl.arange(0, M)
    ic_m = offs_m // K
    k_m = offs_m % K
    wv = tl.load(w_ptr + oc_wbase + offs_m)  # [M]

    biasv = tl.load(bias_ptr + pid_oc)

    l0 = 0
    while l0 < L_out:
        offs_l = l0 + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L_out

        # x2d[j, m] = x[b, ic_m, (l0+j) + k_m]
        row = b_base + (ic_m[None, :]) * L + k_m[None, :]
        col = offs_l[:, None]
        x2d = tl.load(x_ptr + row + col,
                      mask=(mask_l[:, None]) & ((offs_l[:, None] + k_m[None, :]) < L),
                      other=0.0)  # [BLOCK_L, M]

        prod = x2d * wv[None, :]  # [BLOCK_L, M]
        acc = tl.sum(prod, axis=1)  # [BLOCK_L] tree reduce
        acc = acc + biasv

        ge_mask = acc >= 0.0
        tl.store(out_ptr + out_base + offs_l, ge_mask, mask=mask_l)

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
        M = C_in * K
        out = torch.empty((B, C_out, L_out), device=x.device, dtype=torch.bool)

        BLOCK_L = 16
        grid = (B, C_out)
        _conv1d_ge_kernel[grid](
            x, self.conv1d_weights, self.conv1d_bias, out,
            B, C_in, C_out, L, L_out,
            C_IN=C_in, K=K, M=M,
            BLOCK_L=BLOCK_L,
        )
        return out
