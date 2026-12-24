import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1_kernel(
    x_ptr, wt_ptr, bt_ptr, y_ptr,
    B, Cin, W, K, pad,
    BT: tl.constexpr, WT: tl.constexpr, Cout: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)
    n0 = pid_n * BT
    w0 = pid_w * WT
    bidx = tl.arange(0, BT)
    wfull = w0 + tl.arange(0, WT)
    oc = tl.arange(0, Cout)

    acc = tl.zeros((Cout, BT, WT), dtype=x_ptr.dtype.element_ty)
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
    y_ptrs = y_ptr + (n0 + bidx)[None, :, None] * Cout * W + oc[:, None, None] * W + wfull[None, None, :]
    tl.store(y_ptrs, acc)


@triton.jit
def _conv2_kernel(
    y_ptr, wo_ptr, bo_ptr, out_ptr,
    B, W, K, pad,
    BT: tl.constexpr, WT: tl.constexpr, Cout: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)
    n0 = pid_n * BT
    w0 = pid_w * WT
    bidx = tl.arange(0, BT)
    wfull = w0 + tl.arange(0, WT)
    oc = tl.arange(0, Cout)

    acc = tl.zeros((Cout, BT, WT), dtype=y_ptr.dtype.element_ty)
    for oc1 in tl.range(0, Cout):
        for k in tl.range(0, K):
            xs = wfull - k + pad
            mask = (xs >= 0) & (xs < W)
            yp = y_ptr + (n0 + bidx)[None, :, None] * Cout * W + oc1 * W + xs[None, None, :]
            yv = tl.load(yp, mask=mask[None, None, :], other=0.0)  # [1,BT,WT]
            wrow = tl.load(wo_ptr + oc * Cout * K + oc1 * K + k)  # [Cout]
            acc += wrow[:, None, None] * yv
    bo2 = tl.load(bo_ptr + oc)
    acc += bo2[:, None, None]
    o_ptrs = out_ptr + (n0 + bidx)[None, :, None] * Cout * W + oc[:, None, None] * W + wfull[None, None, :]
    tl.store(o_ptrs, acc)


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
        dev = xsrc.device
        ybuf = torch.empty((B, Cout, W), device=dev, dtype=xsrc.dtype)
        out = torch.empty((B, Cout, W), device=dev, dtype=xsrc.dtype)

        BT = 4
        WT = 32
        grid = (triton.cdiv(B, BT), triton.cdiv(W, WT))
        _conv1_kernel[grid](
            xsrc, self.transpose.weight, self.transpose.bias, ybuf,
            B, Cin, W, K, pad, BT, WT, Cout,
        )
        _conv2_kernel[grid](
            ybuf, self.conv1d.weight, self.conv1d.bias, out,
            B, W, K, pad, BT, WT, Cout,
        )
        return out
