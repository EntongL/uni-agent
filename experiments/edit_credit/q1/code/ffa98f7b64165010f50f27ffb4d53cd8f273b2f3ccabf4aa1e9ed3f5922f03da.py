import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_kernel(
    x_ptr,
    w_ptr,
    wb_ptr,
    bias_ptr,
    out_ptr,
    B, C_out, W, K, Wout,
    BLOCK_W: tl.constexpr,
    C_IN: tl.constexpr,
    K_CONST: tl.constexpr,
    P: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    offs_w = tl.arange(0, BLOCK_W)
    offs_p = tl.arange(0, P)
    # padded channel index: real channels 0..C_IN-1, then 0 (duplicated, weight zeroed)
    cin_pad = tl.where(offs_p < C_IN, offs_p, 0)
    w_mask = cin_pad < C_IN  # P-bool: true only for real channels

    x_base = x_ptr + pid_n * (C_IN * W)
    for w0 in tl.range(0, Wout, BLOCK_W):
        wpos = w0 + offs_w
        wmask = wpos < Wout

        acc = tl.zeros((BLOCK_W,), dtype=x_ptr.dtype.element_ty)
        for k in tl.static_range(K_CONST):
            # in-bounds guard: the convolution window must stay inside [0, W)
            win_mask = wmask & (wpos + k < W)
            # sp[p, w] = softplus(x[n, cin_pad[p], wpos+k]); 0 where not a real channel
            xrow = x_base + (cin_pad[:, None] * W) + (wpos[None, :] + k)
            xv = tl.load(xrow, mask=(w_mask[:, None] & win_mask[None, :]), other=0.0)
            sp = tl.log(1.0 + tl.exp(xv))
            sp = tl.where(w_mask[:, None] & win_mask[None, :], sp, 0.0)

            # wv[p] = w[pid_c, cin_pad[p], k]
            wv = tl.load(w_ptr + (pid_c * C_IN + cin_pad) * K + k, mask=w_mask, other=0.0)

            acc += tl.sum(sp * wv[:, None], axis=0)

        wb = tl.load(wb_ptr + pid_c)
        bias = tl.load(bias_ptr + pid_c * Wout + wpos, mask=wmask, other=0.0)
        acc = acc + wb + bias

        obase = out_ptr + pid_n * (C_out * Wout) + pid_c * Wout + wpos
        tl.store(obase, acc, mask=wmask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    @staticmethod
    def _p2(n):
        p = 1
        while p < n:
            p *= 2
            if p >= 16:
                break
        return p

    def forward(self, x):
        B, C_in, W = x.shape
        K = self.kernel_size
        C_out = self.out_channels
        Wout = W - K + 1
        out = torch.empty((B, C_out, Wout), device=x.device, dtype=x.dtype)
        P = self._p2(C_in)
        BLOCK_W = 32
        grid = (B, C_out)
        _softplus_conv1d_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias,
            out, B, C_out, W, K, Wout,
            BLOCK_W=BLOCK_W, C_IN=C_in, K_CONST=K, P=P,
        )
        return out
