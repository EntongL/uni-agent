import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, wt_ptr, bt_ptr, wo_ptr, bo_ptr,
    out_ptr,
    B, Cin, W,
    K, pad,
    BT: tl.constexpr, WT: tl.constexpr, Cout: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)

    n0 = pid_n * BT
    w0 = pid_w * WT

    bidx = tl.arange(0, BT)
    widx = tl.arange(0, WT)
    wfull = w0 + widx
    oc = tl.arange(0, Cout)

    # ---- first conv: y[b,oc,w] = bt[oc] + sum_{ci,k} wt[oc,ci,k] * x[b,ci, w-k+pad] ----
    acc = tl.zeros((Cout, BT, WT), dtype=out_ptr.dtype.element_ty)
    for ci in tl.range(0, Cin):
        for k in tl.range(0, K):
            xs = wfull - k + pad
            mask = (xs >= 0) & (xs < W)
            xp = x_ptr + (n0 + bidx)[None, :, None] * Cin * W + ci * W + xs[None, None, :]
            xv = tl.load(xp, mask=mask[None, None, :], other=0.0)  # [1,BT,WT]
            wrow = tl.load(wt_ptr + oc * Cin * K + ci * K + k)  # [Cout]
            acc += wrow[:, None, None] * xv
    btv = tl.load(bt_ptr + oc)
    acc += btv[:, None, None]
    y_ptrs = out_ptr + (n0 + bidx)[None, :, None] * Cout * W + oc[:, None, None] * W + wfull[None, None, :]
    tl.store(y_ptrs, acc)

    # ---- second conv: y2[b,oc2,w] = bo[oc2] + sum_{oc1,k} wo[oc2,oc1,k] * y[b,oc1,w-k+pad] ----
    acc2 = tl.zeros((Cout, BT, WT), dtype=out_ptr.dtype.element_ty)
    for oc1 in tl.range(0, Cout):
        for k in tl.range(0, K):
            xs = wfull - k + pad
            mask = (xs >= 0) & (xs < W)
            yp = out_ptr + (n0 + bidx)[None, :, None] * Cout * W + oc1 * W + xs[None, None, :]
            yv = tl.load(yp, mask=mask[None, None, :], other=0.0)  # [1,BT,WT]
            wrow = tl.load(wo_ptr + oc * Cout * K + oc1 * K + k)  # [Cout]
            acc2 += wrow[:, None, None] * yv
    bo2 = tl.load(bo_ptr + oc)
    acc2 += bo2[:, None, None]
    o2_ptrs = out_ptr + (n0 + bidx)[None, :, None] * Cout * W + oc[:, None, None] * W + wfull[None, None, :]
    tl.store(o2_ptrs, acc2)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, transpose_dim):
        super().__init__()
        self.transpose = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.conv1d = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.transpose_dim = transpose_dim

    def forward(self, x):
        tx = torch.transpose(x, 1, self.transpose_dim)
        B, Cin, W = tx.shape
        Cout = self.transpose.out_channels
        K = self.transpose.kernel_size[0]
        pad = self.transpose.padding[0]

        xsrc = tx.contiguous()
        ybuf = torch.empty((B, Cout, W), device=xsrc.device, dtype=xsrc.dtype)

        BT = 4
        WT = 32
        grid = (triton.cdiv(B, BT), triton.cdiv(W, WT))
        _conv2d_kernel[grid](
            xsrc, self.transpose.weight, self.transpose.bias,
            self.conv1d.weight, self.conv1d.bias,
            ybuf,
            B, Cin, W, K, pad, BT, WT, Cout,
        )
        return ybuf
