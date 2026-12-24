import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, L, C_in, C_out, K,
    Sx_n, Sx_c, Sx_l,
    Sw_o, Sw_i, Sw_k,
    Sb_o,
    So_n, So_c, So_l,
    BLOCK_OC: tl.constexpr,
    BLOCK_L: tl.constexpr,
    IC: tl.constexpr,
    KC: tl.constexpr,
    EVEN_L: tl.constexpr,
):
    pid_oc = tl.program_id(0)
    pid_l = tl.program_id(1)
    n = tl.program_id(2)

    oc0 = pid_oc * BLOCK_OC
    l0 = pid_l * BLOCK_L

    oc = oc0 + tl.arange(0, BLOCK_OC)
    l = l0 + tl.arange(0, BLOCK_L)

    acc = tl.zeros((BLOCK_OC, BLOCK_L), dtype=tl.float32)
    for ic in tl.static_range(0, IC):
        for k in tl.static_range(0, KC):
            w_val = tl.load(w_ptr + oc * Sw_o + ic * Sw_i + k * Sw_k)
            if EVEN_L:
                x_base = x_ptr + n * Sx_n + ic * Sx_c + (l0 + k) * Sx_l
                xv = tl.load(x_base + tl.arange(0, BLOCK_L) * Sx_l)
            else:
                xo = x_ptr + n * Sx_n + ic * Sx_c + (l + k) * Sx_l
                ok = (l + k) < L
                xv = tl.load(xo, mask=ok, other=0.0)
            acc += xv[None, :] * w_val[:, None]

    bias = tl.load(b_ptr + oc * Sb_o)
    acc += bias[:, None]
    acc = tl.maximum(acc, 0.0)

    if EVEN_L:
        o_base = out_ptr + n * So_n + oc[:, None] * So_c + l0 * So_l
        tl.store(o_base + tl.arange(0, BLOCK_L)[None, :] * So_l, acc)
    else:
        o_base = out_ptr + n * So_n + oc[:, None] * So_c + l[None, :] * So_l
        tl.store(o_base, acc, mask=(l[None, :] < L))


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
        dev = x.device

        out = torch.empty((N, C_out, L), device=dev, dtype=torch.float32)

        BLOCK_OC = min(triton.next_power_of_2(C_out), 64)
        BLOCK_L = min(triton.next_power_of_2(L), 256)
        IC = C_in
        KC = K
        EVEN_L = (L % BLOCK_L) == 0

        def grid(m):
            return (triton.cdiv(C_out, m), triton.cdiv(L, BLOCK_L), N)

        _conv1d_relu_kernel[grid(BLOCK_OC)](
            x, self.conv1d_weights, self.conv1d_bias, out,
            N, L, C_in, C_out, K,
            x.stride(0), x.stride(1), x.stride(2),
            self.conv1d_weights.stride(0), self.conv1d_weights.stride(1), self.conv1d_weights.stride(2),
            self.conv1d_bias.stride(0),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_OC=BLOCK_OC, BLOCK_L=BLOCK_L,
            IC=IC, KC=KC, EVEN_L=EVEN_L,
        )
        return out


def get_inputs():
    batch_size = 512
    in_channels = 64
    return [torch.randn(batch_size, in_channels, 1000)]


def get_init_inputs():
    return [64, 32, 3, (32,)]
