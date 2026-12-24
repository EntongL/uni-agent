import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_maximum_kernel(
    x_ptr, w_ptr, convb_ptr, cb_ptr, out_ptr,
    L, L_out,
    C_in, C_out, K,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n2 = tl.program_id(2)

    m0 = pid_m * BM
    n0 = pid_n2 * BN
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    offs_k = tl.arange(0, C_in * K)

    # im2col row for (n, l): element (ci*K + k) -> x[n, ci, l + k]
    ci = offs_k // K
    kk = offs_k % K
    pos = offs_m[None, :] + kk[:, None]
    x_base = x_ptr + (pid_n * C_in) * L
    m_ok = offs_m < L_out
    a_mask = m_ok[None, :] & (pos >= 0) & (pos < L)
    a = tl.load(x_base + ci[:, None] * L + pos, mask=a_mask, other=0.0)

    w_base = w_ptr + (pid_n * C_in) * C_in * K
    b_mask = offs_n < C_out
    b_mask2 = (offs_n[None, :] < C_out) & (offs_k[:, None] >= 0)
    b = tl.load(w_base + offs_n[None, :] * C_in * K + offs_k[:, None], mask=b_mask2, other=0.0)

    acc = tl.dot(a, b)

    bv = tl.load(convb_ptr + offs_n, mask=b_mask, other=0.0)
    acc += bv[None, :]

    cbv = tl.load(cb_ptr + offs_n, mask=b_mask, other=float("-inf"))
    out = tl.maximum(acc, cbv[None, :])

    op = out_ptr + (pid_n * C_out) * L_out + offs_n[None, :] * L_out + offs_m[:, None]
    tl.store(op, out, mask=m_ok[:, None] & b_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = 0
        self.dilation = 1
        self.groups = 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        N, C_in, L = x.shape
        C_out = self.out_channels
        K = self.kernel_size
        L_out = (L - K) // self.stride + 1

        x = x.contiguous()
        w = self.conv.weight.contiguous()
        convb = self.conv.bias.contiguous()
        cb = self.bias.contiguous()
        out = torch.empty((N, C_out, L_out), device=x.device, dtype=x.dtype)

        BM = 128
        BN = 32
        grid = (N, triton.cdiv(L_out, BM), triton.cdiv(C_out, BN))
        _conv1d_maximum_kernel[grid](
            x, w, convb, cb, out,
            L, L_out, C_in, C_out, K,
            BM, BN,
        )
        return out
