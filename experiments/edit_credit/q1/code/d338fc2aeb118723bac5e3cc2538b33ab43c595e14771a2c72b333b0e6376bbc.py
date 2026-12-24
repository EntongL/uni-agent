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
    K_c: tl.constexpr,
    CIN_c: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_co = tl.program_id(1)
    pid_p = tl.program_id(2)

    offs_k = tl.arange(0, K_c)
    offs_ci = tl.arange(0, CIN_c)
    k_mask = offs_k < K
    ci_mask = offs_ci < C_in

    # Gather x[b, cin, p + k] for all (cin, k).
    x_base = x_ptr + pid_b * (C_in * W) + pid_p
    x_ptrs = x_base + offs_ci[:, None] * W + offs_k[None, :]
    x = tl.load(x_ptrs, mask=(ci_mask[:, None] & k_mask[None, :]), other=0.0)  # [CIN_c, K_c]
    sp = tl.log(1.0 + tl.exp(x))  # softplus

    # Gather weight w[co, cin, k].
    w_ptrs = w_ptr + pid_co * (C_in * K) + offs_ci[:, None] * K + offs_k[None, :]
    w = tl.load(w_ptrs, mask=(ci_mask[:, None] & k_mask[None, :]), other=0.0)  # [CIN_c, K_c]

    acc = tl.sum(sp * w)

    cbias = tl.load(cbias_ptr + pid_co)
    ebias = tl.load(extra_bias_ptr + pid_co)

    out_ptrs = out_ptr + pid_b * (C_out * Wout) + pid_co * Wout + pid_p
    tl.store(out_ptrs, acc + cbias + ebias)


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

        K_c = triton.next_power_of_2(K)
        CIN_c = triton.next_power_of_2(C_in)

        grid = (B, C_out, Wout)
        _softplus_conv1d_kernel[grid](
            x, self.conv_weight, self.conv_bias, self.bias, out,
            B, C_in, C_out, K, W, Wout,
            K_c=K_c, CIN_c=CIN_c,
        )
        return out
