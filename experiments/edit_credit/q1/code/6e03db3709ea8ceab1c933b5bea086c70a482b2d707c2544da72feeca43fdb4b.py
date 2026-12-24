import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad_ln_kernel(
    X, W, BIAS, OUT,
    xh, xw,
    ph_top, pw_left,
    C, Hp, Wp,
    eps,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    hp = tl.program_id(1)

    h0 = hp - ph_top
    h_valid = (h0 >= 0) & (h0 < xh)

    offs_c = tl.arange(0, BLOCK_C)
    c_mask = offs_c < C

    base_c = b * (C * xh * xw) + h0 * xw
    for w0_base in tl.range(0, Wp, BLOCK_W):
        offs_w = w0_base + tl.arange(0, BLOCK_W)
        w0 = offs_w - pw_left
        w_valid = (w0 >= 0) & (w0 < xw) & (offs_w < Wp)

        # X[b, c, h0, w0] -> base_c + c*(xh*xw) + w0
        x_ptr = base_c + offs_c[:, None] * (xh * xw) + w0[None, :]
        mask = c_mask[:, None] & w_valid[None, :]
        val = tl.load(x_ptr, mask=mask, other=0.0)

        m = tl.sum(val, 0) / C
        dv = tl.where(c_mask[:, None], val - m[None, :], 0.0)
        var = tl.sum(dv * dv, 0) / C
        rstd = 1.0 / tl.sqrt(var + eps)
        normed = (val - m[None, :]) * rstd[None, :]

        w_c = tl.load(W + offs_c, mask=c_mask, other=1.0)
        b_c = tl.load(BIAS + offs_c, mask=c_mask, other=0.0)
        normed = normed * w_c[:, None] + b_c[:, None]

        o_ptr = (b * (C * Hp * Wp) + hp * Wp + offs_w)[None, :] \
            + offs_c[:, None] * (Hp * Wp)
        tl.store(OUT + o_ptr, normed, mask=c_mask[:, None] & (offs_w < Wp)[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.num_channels = num_channels
        self.padding = padding
        self.eps = 1e-5
        self.register_buffer("weight", torch.ones(num_channels))
        self.register_buffer("bias", torch.zeros(num_channels))

    def
I'll start by reading the instructions file.

<tool_call>
<function=Read>
<parameter=file_path>
/workspace/var/runs/qwen38-27b-cudallm-formal-h2-knee05-20261209T1020+0800/episodes/cudallm_level2_ZeroPad2d_LayerNorm-4c4b714eadd5493e919fdff9a005ec69/INSTRUCTIONS.md