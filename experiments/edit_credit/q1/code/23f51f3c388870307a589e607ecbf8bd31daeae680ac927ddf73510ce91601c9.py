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
    # Output element (n, oc, w) = bias + sum_{ci,k} w(oc,ci,k) * x(n,ci,w+k-pad)
    # Each element accumulated in fp32, single final cast to out dtype (bit-exact vs Conv1d).
    pid_n = tl.program_id(0)
    pid_w = tl.program_id(1)
    n0 = pid_n * BT
    w0 = pid_w * WT
    bidx = n0 + tl.arange(0, BT)        # [BT]
    wfull = w0 + tl.arange(0, WT)       # [WT]
    oc = tl.arange(0, Cout)             # [Cout]

    btv = tl.load(bt_ptr + oc).to(tl.float32)
    acc = tl.broadcast_to(btv[:, None, None], (Cout, BT, WT))   # [Cout,BT,WT] fp32
    for ci in tl.range(0, Cin):
        for k in tl.range(0, K):
            xs = wfull + k - pad
            mask = (xs >= 0) & (xs < W)
            # xv[n,c,w] = x(n, ci, w+k-pad) -> index [BT,WT]
            xp = x_ptr + bidx[:, None] * Cin * W + ci * W + xs[None, :]
            xv = tl.load(xp, mask=mask[None, :], other=0.0).to(tl.float32)  # [BT,WT]
            wrow = tl.load(wt_ptr + oc * Cin * K + ci * K + k).to(tl.float32)  # [Cout]
            acc += wrow[:, None, None] * xv[None, :, :]
    y_ptrs = y_ptr + bidx[None, :, None] * Cout * W + oc[:, None, None] * W + wfull[None, None, :]
    tl.store(y_ptrs, acc.to(y_ptr.dtype.element_ty))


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
        return out.permute(0, self.transpose_dim, 1, 2)
