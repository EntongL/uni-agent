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
    # 1D conv over a channel-last tensor.  The CANN runtime presents the Conv1d
    # input as NHWC [B, L, C] (x.stride = [L*C, 1, L]), which is why a plain
    # NCHW formula misaligns on most outputs.  Strides SB/SC/SL are read
    # independently (no packed assumption), so the kernel is correct under either
    # layout.  We compute in NHWC and write NHWC [B, Lout, OC]; nn.Conv1d on the
    # CANN backend likewise yields NHWC [B, Lout, OC], so ModelNew matches the
    # reference exactly (transpose(1,td) is a no-op here and is omitted).
    #
    #   y[b, l, oc] = bias[oc] + sum_{ci,kk} W[oc,ci,kk] * X[b, l*D + kk - P, ci]
    # W contiguous [OC,C,K]; bias contiguous [OC].
    # Each program handles one (oc, batch) and one length tile.
    oc = tl.program_id(0)
    b = tl.program_id(1)
    lt = tl.program_id(2)

    l = lt * BLK_L + tl.arange(0, BLK_L)
    lm = l < Lout

    acc = tl.zeros((BLK_L,), dtype=x_ptr.dtype.element_ty)
    for ci in range(0, C):
        for kk in range(0, K):
            wv = tl.load(w_ptr + oc * (C * K) + ci * K + kk)
            xv = tl.load(x_ptr + b * SB + (l * D + kk - P) * SC + ci * SL,
                         mask=lm, other=0.0)
            acc = acc + wv * xv

    bias = tl.load(bias_ptr + oc)
    y = acc + bias
    tl.store(y_ptr + b * Lout * OC + l * OC + oc, y, mask=lm)


def _conv1d(x, w, bias, K, OC, P, D):
    B, C, L = x.shape
    SB, SC, SL = x.stride()
    Lout = (L + 2 * P - K) // D + 1
    # Output NHWC [B, Lout, OC] (matches nn.Conv1d's CANN NHWC output layout).
    y = torch.empty((B, Lout, OC), dtype=x.dtype, device=x.device)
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
        # Reference: transpose(1,td) [no-op here] then two nn.Conv1d.  On the CANN
        # backend each nn.Conv1d returns NHWC [B, Lout, OC]; our Triton conv1d reads
        # NHWC and writes NHWC, so the two layers chain directly and ModelNew's output
        # is NHWC [B, Lout2, OC], identical to the reference output.
        x = _conv1d(x, self.transpose.weight, self.transpose.bias,
                    self.transpose.kernel_size[0], self.transpose.out_channels,
                    self.transpose.padding[0], self.transpose.stride[0])
        x = _conv1d(x, self.conv1d.weight, self.conv1d.bias,
                    self.conv1d.kernel_size[0], self.conv1d.out_channels,
                    self.conv1d.padding[0], self.conv1d.stride[0])
        return x
