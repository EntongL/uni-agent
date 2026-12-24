import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2_kernel(
    y_ptr, wo_ptr, bo_ptr, out_ptr,
    B, W, K, pad,
    BT: tl.constexpr, WT: tl.constexpr, Cout: tl.constexpr,
):
    # y is the native-Conv1d intermediate. out = conv1d(y) = bias + sum_{ci,k} w(oc,ci,k)*y(ci,w+k-pad).
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)
    n0 = pid_n * BT
    w0 = pid_w * WT
    bidx = n0 + tl.arange(0, BT)        # [BT]
    wfull = w0 + tl.arange(0, WT)       # [WT]
    oc = tl.arange(0, Cout)             # [Cout]

    bo2 = tl.load(bo_ptr + oc).to(tl.float32)
    acc = tl.broadcast_to(bo2[:, None, None], (Cout, BT, WT))   # [Cout,BT,WT] fp32
    for oc1 in tl.range(0, Cout):
        for k in tl.range(0, K):
            xs = wfull + k - pad
            mask = (xs >= 0) & (xs < W)
            yp = y_ptr + bidx[:, None] * Cout * W + oc1 * W + xs[None, :]
            yv = tl.load(yp, mask=mask[None, :], other=0.0).to(tl.float32)  # [BT,WT]
            wrow = tl.load(wo_ptr + oc * Cout * K + oc1 * K + k).to(tl.float32)  # [Cout]
            acc += wrow[:, None, None] * yv[None, :, :]
    o_ptrs = out_ptr + bidx[None, :, None] * Cout * W + oc[:, None, None] * W + wfull[None, None, :]
    tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        tx = torch.transpose(x, 1, self.transpose_dim)
        B, Cin, W = tx.shape
        Cout = self.conv1d.out_channels
        K = self.conv1d.kernel_size[0]
        pad = self.conv1d.padding[0]

        # Keep conv1 NATIVE (native-accumulation path) -> clean fp16 intermediate.
        y = self.transpose(tx).contiguous()
        dev = y.device
        out = torch.empty((B, Cout, W), device=dev, dtype=y.dtype)

        BT = 4
        WT = 32
        grid = (triton.cdiv(B, BT), triton.cdiv(W, WT))
        _conv2_kernel[grid](
            y, self.conv1d.weight, self.conv1d.bias, out,
            B, W, K, pad, BT, WT, Cout,
        )
        return out
