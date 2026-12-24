import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_conv1d_bias_kernel(
    x_ptr,          # [B, C_in, W]
    w_ptr,          # [C_out, C_in, K]
    cb_ptr,         # [C_out]
    bias_ptr,       # [C_out, 1]
    out_ptr,        # [B, C_out, W - K + 1]
    B, C_out, W,
    C_in: tl.constexpr, K: tl.constexpr,
    M: tl.constexpr, P: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_oc = tl.program_id(1)
    pid_wb = tl.program_id(2)

    m_off = pid_wb * M + tl.arange(0, M)
    m_mask = m_off < (W - K + 1)

    r = tl.arange(0, P)
    p_mask = r < C_in
    ks = tl.arange(0, K)

    # x[b, c_in, m_off + k] for all (c_in, k)
    idx = m_off[None, None, :] + ks[:, None, :]
    base = x_ptr + pid_b * C_in * W
    xv = tl.load(base + r[None, :, None] * W + idx,
                 mask=(m_mask[None, None, :] & (idx < W) & p_mask[None, :, None]),
                 other=0.0)
    # softplus(x) = log1p(exp(x))
    xv = tl.log(1.0 + tl.exp(xv))
    # xv: [K, P, M]

    # wv[c_in, k] = w[oc, c_in, k]
    wv = tl.load(w_ptr + pid_oc * C_in * K + r[:, None] * K + ks[None, :],
                 mask=p_mask[:, None], other=0.0)
    # wv: [P, K] -> transpose to [K, P]
    wv = tl.trans(wv)

    # dot: [K, P] @ [P, M] -> [K, M]; sum over k -> [M]
    acc = tl.dot(wv, xv)
    acc = tl.sum(acc, axis=0)

    cb = tl.load(cb_ptr + pid_oc)
    bias = tl.load(bias_ptr + pid_oc)
    acc = acc + cb + bias

    optr = out_ptr + (pid_b * C_out + pid_oc) * (W - K + 1) + m_off
    tl.store(optr, acc, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C_in, W = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L = W - K + 1

        out = torch.empty((B, C_out, L), device=x.device, dtype=x.dtype)
        M = 32
        P = 16
        grid = (B, C_out, triton.cdiv(L, M))
        _softplus_conv1d_bias_kernel[grid](
            x, self.conv1d.weight, self.conv1d.bias, self.bias, out,
            B, C_out, W, C_in, K, M, P,
        )
        return out
