import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_forward_kernel(
    x_ptr,          # [N, C_in, L]
    w_ptr,          # [C_out, C_in, K]
    b_ptr,          # [C_out]
    out_ptr,        # [N, C_out, L_out]
    N, L, C_out, L_out,
    S, D, P,
    C_in: tl.constexpr,
    K: tl.constexpr,
    BLOCK_L: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_l = tl.program_id(2)

    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = l_offs < L_out

    acc = tl.zeros((BLOCK_L,), dtype=x_ptr.dtype.element_ty)

    # Per-tap accumulation (BLOCK_K=1): no power-of-2 padding contamination.
    for k in tl.static_range(0, K):
        for c in tl.static_range(0, C_in):
            # input index for tap k at each output position l
            x_pos = l_offs * S + k * D - P
            x_mask = l_mask & (x_pos < L) & (x_pos >= 0)
            x_vec = tl.load(x_ptr + (pid_n * C_in + c) * L + x_pos, mask=x_mask)
            w_val = tl.load(w_ptr + (pid_o * C_in + c) * K + k)
            acc += x_vec * w_val

    if HAS_BIAS:
        acc += tl.load(b_ptr + pid_o)

    out_idx = (pid_n * C_out + pid_o) * L_out + l_offs
    tl.store(out_ptr + out_idx, acc, mask=l_mask)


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
            self.register_parameter('bias', None)
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        if bias:
            fan_in = in_channels * kernel_size
            bound = 1.0 / (fan_in ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        N, C_in, L = x.shape
        K = self.kernel_size
        C_out = self.out_channels
        S = self.stride
        P = self.padding
        D = self.dilation

        L_out = (L + 2 * P - D * (K - 1) - 1) // S + 1

        w = self.weight
        b = self.bias
        out = torch.empty((N, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_L = 64

        grid = (N, C_out, triton.cdiv(L_out, BLOCK_L))
        _conv1d_forward_kernel[grid](
            x, w, b, out,
            N, L, C_out, L_out,
            S, D, P,
            C_in=C_in, K=K,
            BLOCK_L=BLOCK_L,
            HAS_BIAS=(b is not None),
        )
        return out
