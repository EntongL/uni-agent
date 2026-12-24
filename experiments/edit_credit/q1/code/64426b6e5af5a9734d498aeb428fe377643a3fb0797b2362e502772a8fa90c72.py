import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(
    x_ptr, wt_ptr, bt_ptr, wo_ptr, bo_ptr,
    out_ptr,
    B, Cin, Cout, W,
    K, pad,
    BT, CT, WT,
):
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)

    n0 = pid_n * BT
    w0 = pid_w * WT

    wt_ptrs = wt_ptr + tl.arange(0, Cout)[:, None] * Cin * K + tl.arange(0, Cin)[None, :] * K + tl.arange(0, K)[None, None]
    wt = tl.load(wt_ptrs)  # [Cout, Cin, K]
    bt = tl.load(bt_ptr + tl.arange(0, Cout))
    wo = tl.load(wo_ptr + tl.arange(0, Cout)[:, None] * Cout * K + tl.arange(0, Cout)[None, :] * K + tl.arange(0, K)[None, None])
    bo = tl.load(bo_ptr + tl.arange(0, Cout))

    nw = tl.arange(0, WT)
    nw_full = w0 + nw

    # ---- first conv: y[b,oc,w] = bt[oc] + sum_{ci,k} wt[oc,ci,k] * x[b,ci, w-k+pad] ----
    acc = tl.zeros((BT, WT), dtype=out_ptr.dtype.element_ty)
    for ci in tl.range(0, Cin):
        for k in tl.range(0, K):
            xs = nw_full - k + pad
            mask = (xs >= 0) & (xs < W)
            xp = x_ptr + (n0[:, None] * Cin + ci) * W + xs[None, :]
            xv = tl.load(xp, mask=mask[:, None], other=0.0)
            wrow = tl.load(wt_ptr + tl.arange(0, Cout) * Cin * K + ci * K + k)
            acc += xv * wrow[None, :]
    acc += bt[None, :]
    # y[b,oc,w]
    y_ptrs = out_ptr + (n0[:, None] * Cout + tl.arange(0, Cout)[None, :]) * W + nw_full[None, :]
    tl.store(y_ptrs, acc)

    # ---- second conv: y2[b,oc2,w] = bo[oc2] + sum_{oc1,k} wo[oc2,oc1,k] * y[b,oc1,w-k+pad] ----
    # read y from out buffer, compute into acc2 [Cout, BT, WT]
    acc2 = tl.zeros((Cout, BT, WT), dtype=out_ptr.dtype.element_ty)
    for oc1 in tl.range(0, Cout):
        for k in tl.range(0, K):
            xs = nw_full - k + pad
            mask = (xs >= 0) & (xs < W)
            yp = out_ptr + (n0[None, :, None] * Cout + oc1) * W + xs[None, None, :]
            yv = tl.load(yp, mask=mask[None, None, :], other=0.0)
            wrow = tl.load(wo_ptr + tl.arange(0, Cout) * Cout * K + oc1 * K + k)
            acc2 += yv * wrow[:, None, None]
    acc2 += bo[:, None, None]
    # store y2[b,oc2,w]
    o2_ptrs = out_ptr + (n0[None, :, None] * Cout + tl.arange(0, Cout)[:, None, None]) * W + nw_full[None, None, :]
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

        # contiguous source for kernel
        xsrc = tx.contiguous()

        ybuf = torch.empty((B, Cout, W), device=xsrc.device, dtype=xsrc.dtype)

        BT = 4
        WT = 32
        CT = Cout
        grid = (triton.cdiv(B, BT), triton.cdiv(W, WT))
        _conv2d_kernel[grid](
            xsrc, self.transpose.weight, self.transpose.bias,
            self.conv1d.weight, self.conv1d.bias,
            ybuf,
            B, Cin, Cout, W, K, pad, BT, CT, WT,
        )
        return ybuf
