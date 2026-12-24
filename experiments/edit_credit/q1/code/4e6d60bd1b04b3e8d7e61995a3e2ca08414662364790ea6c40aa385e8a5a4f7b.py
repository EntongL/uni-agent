import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr,          # [B, C_in, W]
    w_ptr,          # [C_out, C_in, K]
    cbias_ptr,      # [C_out]
    extra_bias_ptr, # [C_out, 1]
    out_ptr,        # [B, C_out, Wout]
    B, C_in, C_out, K, W, Wout,
    BLOCK_C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    K_c: tl.constexpr,
    CIN_c: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_p = tl.program_id(2)

    offs_c = tl.arange(0, BLOCK_C)
    offs_p = tl.arange(0, BLOCK_P)
    offs_k = tl.arange(0, K_c)
    offs_ci = tl.arange(0, CIN_c)

    c_mask = offs_c < C_out
    p_mask = offs_p < Wout

    # Softplus over the K input positions for every (batch, cin, k).
    x_base = x_ptr + pid_b * (C_in * W)
    x_ptrs = x_base + offs_ci[None, :] * W + (pid_p * BLOCK_P + offs_p[:, None] + offs_k[None, None, :])
    x_ptrs = x_ptrs.reshape(BLOCK_P, CIN_c * K_c)
    x_mask = (offs_p[:, None] < Wout) & (offs_k[None, :] < K)
    x_mask = x_mask.reshape(BLOCK_P, CIN_c * K_c)
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)
    sp = tl.log(1.0 + tl.exp(x))

    # Gather weights [K, CIN] -> reshape to [K, CIN, 1] * [1, P, 1] -> sum over K.
    w_ptrs = w_ptr + offs_c[None, None, :] * (C_in * K) + offs_ci[:, None, :] * K + offs_k[None, :, :]
    w_mask = (offs_c[None, None, :] < C_out)
    w = tl.load(w_ptrs, mask=w_mask, other=0.0)  # [K, CIN, BLOCK_C]
    sp_t = sp.permute(1, 0)  # [CIN, K, BLOCK_P]
    prod = sp_t[:, :, :, None] * w[None, :, :, :]  # [CIN, K, BLOCK_P, BLOCK_C]
    acc = tl.sum(prod, axis=1)  # [CIN, BLOCK_P, BLOCK_C]
    acc = tl.sum(acc, axis=0)  # [BLOCK_P, BLOCK_C]

    cbias_ptrs = cbias_ptr + offs_c
    cbias = tl.load(cbias_ptrs, mask=c_mask, other=0.0)
    eb_ptrs = extra_bias_ptr + offs_c
    ebias = tl.load(eb_ptrs, mask=c_mask, other=0.0)

    out_ptrs = out_ptr + pid_b * (C_out * Wout) + offs_c[None, :] * Wout + (pid_p * BLOCK_P + offs_p[:, None])
    out_mask = (offs_c[None, :] < C_out) & (offs_p[:, None] < Wout)
    res = acc + cbias[None, :] + ebias[None, :]
    tl.store(out_ptrs, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.conv_bias = nn.Parameter(torch.randn(out_channels))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        Wout = W - K + 1
        out = torch.empty((B, C_out, Wout), device=x.device, dtype=x.dtype)

        BLOCK_C = 32
        BLOCK_P = 16
        K_c = triton.next_power_of_2(K)
        CIN_c = triton.next_power_of_2(C_in)

        grid = (B, C_out, triton.cdiv(Wout, BLOCK_P))
        _softplus_conv1d_kernel[grid](
            x, self.conv_weight, self.conv_bias, self.bias, out,
            B, C_in, C_out, K, W, Wout,
            BLOCK_C=BLOCK_C, BLOCK_P=BLOCK_P, K_c=K_c, CIN_c=CIN_c,
        )
        return out
