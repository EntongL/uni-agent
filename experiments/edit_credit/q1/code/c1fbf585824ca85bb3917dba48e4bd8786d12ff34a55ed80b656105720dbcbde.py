import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_relu_flat(
    x_ptr, w_ptr, b_ptr, out_ptr,
    B, C_in, C_out, L, K, L_out,
    N_CO_L,      # C_out * L_out
    N_TOTAL,     # B * C_out * L_out
    BLOCK_IC: tl.constexpr,
):
    start = tl.program_id(0)
    stride = tl.num_programs(0)

    ic = tl.arange(0, BLOCK_IC)
    ic_mask = (ic < C_in)

    for flat in tl.range(start, N_TOTAL, stride):
        # decompose flat = b * (C_out*L_out) + co * L_out + t
        rem = flat % N_CO_L
        b = flat // N_CO_L
        t = rem % L_out
        co = rem // L_out

        accv = tl.zeros((BLOCK_IC,), dtype=x_ptr.dtype.element_ty)
        for k in tl.range(0, K):
            xpos = (b * C_in + ic) * L + (t + k)
            x_vals = tl.load(x_ptr + xpos, mask=ic_mask, other=0.0)
            wpos = (co * C_in + ic) * K + k
            w_vals = tl.load(w_ptr + wpos, mask=ic_mask, other=0.0)
            accv += x_vals * w_vals
        total = tl.sum(accv)
        bval = tl.load(b_ptr + co)
        total = total + bval
        total = tl.maximum(total, 0.0)
        opos = (b * C_out + co) * L_out + t
        tl.store(out_ptr + opos, total)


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
        B, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = L - K + 1

        x = x.contiguous()
        w = self.conv1d_weights.contiguous()
        b = self.conv1d_bias.contiguous()

        out = torch.empty((B, C_out, L_out), device=x.device, dtype=x.dtype)

        BLOCK_IC = max(triton.next_power_of_2(C_in), 1)
        N_CO_L = C_out * L_out
        N_TOTAL = B * C_out * L_out

        # fixed grid of programs, each loops a strided subset of flat outputs
        NUM_PROG = 2048
        grid = (NUM_PROG,)
        _conv1d_relu_flat[grid](
            x, w, b, out,
            B, C_in, C_out, L, K, L_out,
            N_CO_L, N_TOTAL,
            BLOCK_IC=BLOCK_IC,
        )
        return out
