import torch
import torch.nn as nn
import triton
import triton.language as tl


# Conv1d forward (NCHW), fp32 elementwise (no tl.dot / tl.trans / tl.broadcast_to).
#   out[n, oc, po] = bias[oc] + sum_{ic} sum_{k} weight[oc, ic, k]
#                                     * x[n, ic, po*stride - padding + k*dilation]
# One Triton program per (n, oc); the (ic,k) reduction is a masked tl.sum.
# tl.arange sizes are Python literals and never fed by a runtime param.


@triton.jit
def _conv1d_fwd(
    x_ptr,          # [N, IC, W]
    w_ptr,          # [OC, IC, KRED]
    b_ptr,          # [OC]
    out_ptr,        # [N, OC, PO]
    params,         # [5] float32: stride, dilation, padding, IC, KRED
    n_oc, n_ic, n_k,
    n_po, n_w,
    BN,
):
    pid_n = tl.program_id(0)
    pid_oc = tl.program_id(1)

    stride = tl.load(params + 0)
    dilation = tl.load(params + 1)
    padding = tl.load(params + 2)
    IC = tl.load(params + 3).to(tl.int32)
    KRED = tl.load(params + 4).to(tl.int32)

    n = pid_n
    oc = pid_oc

    offs_k = tl.arange(0, 32)
    k_valid = offs_k < n_k
    ic = offs_k // KRED
    kk = offs_k % KRED

    po = tl.arange(0, 64)
    po_valid = po < n_po

    # weight[oc, ic, kk]  -> [32]
    w = tl.load(w_ptr + oc * (n_ic * n_k) + ic * n_k + kk, mask=k_valid, other=0.0)

    # x[n, ic, pos] where pos = oc*stride - padding + kk*dilation  -> [32,64]
    pos = oc * stride - padding + kk * dilation
    xv = tl.load(
        x_ptr + n * (n_ic * n_w) + ic[:, None] * n_w + pos[:, None] + po[None, :],
        mask=k_valid[:, None] & po_valid[None, :] & (pos[:, None] >= 0) & (pos[:, None] < n_w),
        other=0.0,
    )

    acc = tl.sum(w[:, None] * xv, 0)  # [64]
    acc += tl.load(b_ptr + oc)

    tl.store(out_ptr + n * (n_oc * n_po) + oc * n_po + po, acc, mask=po_valid)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv1d.weight
        bias = self.conv1d.bias
        N, IC, W = x.shape
        OC, _, KRED = weight.shape
        stride = self.conv1d.stride[0]
        dilation = self.conv1d.dilation[0]
        padding = self.conv1d.padding[0]
        PO = (W + 2 * padding - dilation * (KRED - 1) - 1) // stride + 1

        out = torch.empty((N, OC, PO), dtype=x.dtype, device=x.device)
        params = torch.tensor(
            [float(stride), float(dilation), float(padding), float(IC), float(KRED)],
            dtype=torch.float32, device=x.device,
        )

        n_k = IC * KRED
        BN = 64
        grid = (N, OC)
        _conv1d_fwd[grid](
            x, weight, bias, out, params,
            OC, IC, n_k, PO, W,
            BN,
        )
        return out
