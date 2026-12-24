import torch
import torch.nn as nn
import triton
import triton.language as tl


# Conv1d forward (NCHW), fp32 elementwise.
#   out[n, oc, po] = bias[oc] + sum_{ic} sum_{k} weight[oc, ic, k]
#                                     * x[n, ic, po*stride - padding + k*dilation]
# One Triton program per (n, oc). The (ic,k) reduction and the po tile are
# scalar-pointer loads/sums in nested tl.range loops (base_ptr + scalar int
# offset, 1-D mask, dtype-consistent `other`). This avoids 2-D pointer arrays
# and 2-D tl.broadcast_to, which the Ascend NPU Triton frontend rejects.
# tl.arange sizes are Python literals; loop bounds are constexpr; no runtime
# value feeds tl.arange.


@triton.jit
def _conv1d_fwd(
    x_ptr,          # [N, IC, W]
    w_ptr,          # [OC, IC, KRED]
    b_ptr,          # [OC]
    out_ptr,        # [N, OC, PO]
    params,         # [5] float32: stride, dilation, padding, IC, KRED
    n_oc, n_ic, n_k,
    n_po, n_w,
    KRED,
    BLOCK_PO,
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
    bias = tl.load(b_ptr + oc)

    po = tl.arange(0, BLOCK_PO)
    po_valid = po < n_po

    out = tl.zeros((BLOCK_PO,), dtype=x_ptr.dtype.element_ty)

    for ic in tl.range(0, IC):
        for kk in tl.range(0, KRED):
            wval = tl.load(w_ptr + oc * n_k + ic * KRED + kk)
            pos = oc * stride - padding + kk * dilation
            xv = tl.load(
                x_ptr + n * (n_ic * n_w) + ic * n_w + pos + po,
                mask=(pos >= 0) & (pos < n_w) & po_valid,
                other=tl.zeros((BLOCK_PO,), dtype=x_ptr.dtype.element_ty),
            )
            out += wval * xv

    out += bias
    tl.store(out_ptr + n * (n_oc * n_po) + oc * n_po + po, out, mask=po_valid)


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
        BLOCK_PO = 256
        grid = (N, OC)
        _conv1d_fwd[grid](
            x, weight, bias, out, params,
            OC, IC, n_k, PO, W,
            KRED,
            BLOCK_PO,
        )
        return out
