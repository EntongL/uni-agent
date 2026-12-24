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
    BLOCK_K: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_l = tl.program_id(2)

    l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = l_offs < L_out

    acc = tl.zeros((BLOCK_L,), dtype=x_ptr.dtype.element_ty)

    for k in tl.static_range(0, K, BLOCK_K):
        k_offs = k + tl.arange(0, BLOCK_K)
        for c in tl.static_range(0, C_in, BLOCK_C):
            c_offs = c + tl.arange(0, BLOCK_C)

            # general 1d conv: input index = l*S + k*D - P
            x_pos = l_offs[:, None] * S + k_offs[None, :] * D - P
            x_idx = (pid_n * C_in + c_offs[None, :]) * L + x_pos
            x_tile = tl.load(x_ptr + x_idx, mask=(l_mask[:, None] & (x_pos < L) & (x_pos >= 0)))

            w_idx = (pid_o * C_in + c_offs[None, :]) * K + k_offs[None, :]
            w_tile = tl.load(w_ptr + w_idx)

            acc += tl.sum(x_tile * w_tile, axis=1)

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
        # Expose weights under the bare top-level names `weight`/`bias` so a
        # harness that syncs parameters by top-level name matches them.
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)
        # initialize like nn.Conv1d (kaiming_uniform_ on weight, uniform_ on bias)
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

        BLOCK_L = 32
        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_C = 1

        grid = (N, C_out, triton.cdiv(L_out, BLOCK_L))
        _conv1d_forward_kernel[grid](
            x, w, b, out,
            N, L, C_out, L_out,
            S, D, P,
            C_in=C_in, K=K,
            BLOCK_L=BLOCK_L, BLOCK_K=BLOCK_K, BLOCK_C=BLOCK_C,
            HAS_BIAS=(b is not None),
        )
        return out
