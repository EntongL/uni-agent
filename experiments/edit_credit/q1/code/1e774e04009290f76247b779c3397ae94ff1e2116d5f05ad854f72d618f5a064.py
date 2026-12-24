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
    NT,
    K_c: tl.constexpr,
    CIN_c: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    offs_ci3 = tl.arange(0, CIN_c)[:, None, None]
    offs_k3 = tl.arange(0, K_c)[None, :, None]
    offs_p3 = tl.arange(0, BLOCK_P)[None, None, :]
    offs_ci2 = tl.arange(0, CIN_c)[:, None]
    offs_k2 = tl.arange(0, K_c)[None, :]
    k_mask = offs_k2 < K
    ci_mask = offs_ci2 < C_in

    for t in range(pid, NT, nprog):
        b = t // C_out
        co = t - b * C_out

        p_lo = (t % Wout) * BLOCK_P
        p_offs = p_lo + tl.arange(0, BLOCK_P)
        p_mask = p_offs < Wout

        # Gather x[b, cin, p + k] for all (cin, k, p).
        x_base = x_ptr + b * (C_in * W) + p_lo
        x_ptrs = x_base + offs_ci3 * W + offs_k3 + offs_p3
        x_mask = (ci_mask[:, None, None] & k_mask[None, :, None] & p_mask[None, None, :])
        x = tl.load(x_ptrs, mask=x_mask, other=0.0)  # [CIN_c, K_c, BLOCK_P]
        sp = tl.log(1.0 + tl.exp(x))  # softplus

        # Gather weight w[co, cin, k].
        w_ptrs = w_ptr + co * (C_in * K) + offs_ci2 * K + offs_k2
        w = tl.load(w_ptrs, mask=(ci_mask & k_mask), other=0.0)  # [CIN_c, K_c]

        acc = tl.sum(sp * w[:, :, None], axis=1)  # [CIN_c, BLOCK_P]
        acc = tl.sum(acc, axis=0)  # [BLOCK_P]

        cbias = tl.load(cbias_ptr + co)
        ebias = tl.load(extra_bias_ptr + co)

        out_ptrs = out_ptr + b * (C_out * Wout) + co * Wout + p_offs
        tl.store(out_ptrs, acc + cbias + ebias, mask=p_mask)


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

        BLOCK_P = 16
        K_c = triton.next_power_of_2(K)
        CIN_c = triton.next_power_of_2(C_in)
        Wout_pb = triton.cdiv(Wout, BLOCK_P)
        NT = B * C_out * Wout_pb

        grid = (256,)
        _softplus_conv1d_kernel[grid](
            x, self.conv_weight, self.conv_bias, self.bias, out,
            B, C_in, C_out, K, W, Wout,
            NT,
            K_c=K_c, CIN_c=CIN_c, BLOCK_P=BLOCK_P,
        )
        return out
