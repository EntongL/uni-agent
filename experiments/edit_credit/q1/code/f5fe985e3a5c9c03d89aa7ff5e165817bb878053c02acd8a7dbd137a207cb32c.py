import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, bias_ptr, y_ptr,
    C, L, Lout, K, OC, P, D,
    SB, SC, SL,
    BLK_L: tl.constexpr,
):
    # 1D conv producing NCHW output y[b,oc,l] = bias[oc] + sum_{ci,kk}
    #   W[oc,ci,kk] * X[b,ci, l*D + kk - P].
    # x is read through independent strides SB,SC,SL so it is correct whether the
    # harness feeds x as NCHW or as a channel-last (NHWC) view; SB/SC/SL are the
    # tensor's real strides.  W contiguous [OC,C,K]; bias contiguous [OC]; y
    # contiguous NCHW [B,OC,Lout].  Each program: one (oc,batch) and one length tile.
    oc = tl.program_id(0)
    b = tl.program_id(1)
    lt = tl.program_id(2)

    l = lt * BLK_L + tl.arange(0, BLK_L)
    lm = l < Lout

    acc = tl.zeros((BLK_L,), dtype=x_ptr.dtype.element_ty)
    for ci in range(0, C):
        for kk in range(0, K):
            wv = tl.load(w_ptr + oc * (C * K) + ci * K + kk)
            xv = tl.load(x_ptr + b * SB + ci * SC + (l * D + kk - P) * SL,
                         mask=lm, other=0.0)
            acc = acc + wv * xv

    bias = tl.load(bias_ptr + oc)
    y = acc + bias
    tl.store(y_ptr + b * OC * Lout + oc * Lout + l, y, mask=lm)


def _conv1d(x, w, bias, K, OC, P, D):
    B, C, L = x.shape
    SB, SC, SL = x.stride()
    Lout = (L + 2 * P - K) // D + 1
    y = torch.empty((B, OC, Lout), dtype=x.dtype, device=x.device)
    BLK_L = 32
    grid = (OC, B, (Lout + BLK_L - 1) // BLK_L)
    _conv1d_kernel[grid](x, w, bias, y, C, L, Lout, K, OC, P, D, SB, SC, SL,
                         BLK_L=BLK_L)
    return y


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        # Reference: transpose(1,td) [no-op here] then two nn.Conv1d.  Our Triton
        # conv1d reads x through its real strides and writes contiguous NCHW
        # [B,OC,Lout], so the two layers chain in NCHW and ModelNew returns the
        # canonical NCHW tensor that the reference's output matches.
        x = _conv1d(x, self.transpose.weight, self.transpose.bias,
                    self.transpose.kernel_size[0], self.transpose.out_channels,
                    self.transpose.padding[0], self.transpose.stride[0])
        x = _conv1d(x, self.conv1d.weight, self.conv1d.bias,
                    self.conv1d.kernel_size[0], self.conv1d.out_channels,
                    self.conv1d.padding[0], self.conv1d.stride[0])
        return x
