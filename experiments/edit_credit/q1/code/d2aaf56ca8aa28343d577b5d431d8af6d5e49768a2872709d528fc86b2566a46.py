import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_ge_tile(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C_in, C_out, L, K, L_out,
    BLOCK_IC: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_b = tl.program_id(0)     # over B
    pid_co = tl.program_id(1)    # over C_out

    ic = tl.arange(0, BLOCK_IC)
    tt = tl.arange(0, BLOCK_T)
    ic_mask = (ic < C_in)

    for tb0 in tl.range(0, L_out, BLOCK_T):
        ttg = tb0 + tt
        t_mask = (ttg < L_out)

        acc = tl.zeros((BLOCK_T,), dtype=x_ptr.dtype.element_ty)
        for k in tl.range(0, K):
            # x[b, ic, tb0 + k + tt]  -> (BLOCK_IC, BLOCK_T)
            xpos = (pid_b * C_in + ic)[:, None] * L + (tb0 + k + ttg)[None, :]
            xm = ic_mask[:, None] & t_mask[None, :]
            xtile = tl.load(x_ptr + xpos, mask=xm, other=0.0)
            # w[co, ic, k] -> (BLOCK_IC,)
            wpos = (pid_co * C_in + ic) * K + k
            wv = tl.load(w_ptr + wpos, mask=ic_mask, other=0.0)
            acc += tl.sum(xtile * wv[:, None], 0)

        bval = tl.load(b_ptr + pid_co)
        acc = acc + bval
        is_ge = acc >= 0.0

        opos = (pid_b * C_out + pid_co) * L_out + ttg
        omask = t_mask
        tl.store(out_ptr + opos, is_ge, mask=omask)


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

        out = torch.empty((B, C_out, L_out), device=x.device, dtype=torch.bool)

        BLOCK_IC = max(triton.next_power_of_2(C_in), 1)
        BLOCK_T = 32
        grid = (B, C_out)
        _conv1d_ge_tile[grid](
            x, w, b, out,
            C_in, C_out, L, K, L_out,
            BLOCK_IC=BLOCK_IC,
            BLOCK_T=BLOCK_T,
        )
        return out
