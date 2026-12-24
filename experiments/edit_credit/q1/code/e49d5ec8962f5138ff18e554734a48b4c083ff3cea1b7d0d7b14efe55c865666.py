import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused  transpose(x,1,d) -> Conv1d -> Conv1d  done in Triton.
#
# Reference:
#     x  = transpose(x, 1, transpose_dim)        # [N, Ci, L]
#     y  = conv1(x)   Conv1d(Ci->Co, k, s, p)    # [N, Co, L2]
#     z  = conv2(y)   Conv1d(Co->Co, k, s, p)    # [N, Co, L3]
#
# Exact fusion of the two convs into ONE im2col GEMM over the original input:
#     W2_eff[o2, ci, k] = sum_o1 conv2w[o2,o1] * conv1w[o1,ci,k]
#     b2_eff[o2]        = bias2[o2] + sum_o1 conv2w[o2,o1] * conv1b[o1]
#     z[n,o2,w2] = b2_eff[o2] + sum_ci,k W2_eff[o2,ci,k] * in_t[n,ci, w2*s - (K-1-k)]
# where in_t[n,ci,pos] = x[n,ci,pos - p] after the transpose.
# ---------------------------------------------------------------------------


@triton.jit
def _bias_seed_kernel(
    b_ptr,          # b2_eff : [Co]
    out_ptr,        # [N, Wout, Co]
    N, Wout,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // Wout
    w2 = pid % Wout
    o2 = tl.arange(0, BM)
    bv = tl.load(b_ptr + o2)
    op = out_ptr + n * Wout * BM + w2 * BM + o2
    tl.store(op, bv)


@triton.jit
def _conv_im2col_kernel(
    x_ptr,          # in_t : [N, Ci, L]  contiguous
    w_ptr,          # W2_eff : [Co, Ci, K]  contiguous (o2, ci, k)
    out_ptr,        # [N, Wout, Co]  (already seeded with b2_eff)
    N, Ci, L, K, stride_x, Wout,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // Wout
    w2 = pid % Wout

    o2 = tl.arange(0, BM)
    ci = tl.arange(0, BK)

    base = n * Ci * L
    for k in tl.static_range(K):
        pos = (w2 * stride_x) - (K - 1 - k)
        ci_pos = ci + pos
        ok = (ci_pos >= 0) & (ci_pos < L)
        xv = tl.load(x_ptr + base + ci_pos * Ci + ci, mask=ok, other=0.0)  # [BK]
        wv = tl.load(w_ptr + o2[:, None] * (Ci * K) + ci[None, :] * K + k)  # [BM, BK]
        acc = tl.dot(wv, xv[:, None], out_dtype=xv.dtype)
        op = out_ptr + n * Wout * BM + w2 * BM + o2
        old = tl.load(op)
        tl.store(op, old + acc)


@triton.jit
def _copy_nwc_to_ncw_kernel(
    nwc_ptr,        # [N, Wout, Co]
    nchw_ptr,       # [N, Co, Wout]
    Wout, Co,
    BW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)
    w = pid_w * BW + tl.arange(0, BW)
    oc = tl.arange(0, Co)
    ok = w < Wout
    v = tl.load(nwc_ptr + pid_n * Wout * Co + w[:, None] * Co + oc[None, :], mask=ok[:, None], other=0.0)
    tl.store(nchw_ptr + pid_n * Co * Wout + oc[:, None] * Wout + w[None, :], tl.trans(v), mask=ok[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.transpose_dim = transpose_dim
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        x = x.contiguous()
        N, Ci, L = x.shape
        Co = self.out_channels
        K = self.kernel_size
        sx = self.stride
        p = self.padding
        Wout = (L + 2 * p - K) // sx + 1

        # --- leading transpose (reference op 1) ---
        if self.transpose_dim != 1:
            in_t = torch.transpose(x, 1, self.transpose_dim).contiguous()
            L = in_t.shape[2]
            Wout = (L + 2 * p - K) // sx + 1
        else:
            in_t = x

        # --- fused effective weight / bias (small GEMMs, PyTorch) ---
        w1 = self.transpose.weight      # [Co, Ci, K]
        b1 = self.transpose.bias        # [Co]
        w2 = self.conv1d.weight         # [Co, Co, K]
        b2 = self.conv1d.bias           # [Co]
        W2_eff = torch.matmul(w2, w1).contiguous()   # [Co, Ci, K]
        b2_eff = (b2 + torch.matmul(w2, b1)).contiguous()  # [Co]

        out_t = torch.empty((N, Wout, Co), device=x.device, dtype=x.dtype)

        BM = triton.next_power_of_2(Co)
        BK = triton.next_power_of_2(Ci)
        if BM < 16:
            BM = 16
        if BK < 16:
            BK = 16

        grid = (N * Wout,)
        _bias_seed_kernel[grid](b2_eff, out_t, N, Wout, BM=BM)
        _conv_im2col_kernel[grid](in_t, W2_eff, out_t, N, Ci, L, K, sx, Wout, BM=BM, BK=BK)

        out = torch.empty((N, Co, Wout), device=x.device, dtype=x.dtype)
        BW = 16
        grid2 = (N, triton.cdiv(Wout, BW))
        _copy_nwc_to_ncw_kernel[grid2](out_t, out, Wout, Co, BW=BW)

        return out
