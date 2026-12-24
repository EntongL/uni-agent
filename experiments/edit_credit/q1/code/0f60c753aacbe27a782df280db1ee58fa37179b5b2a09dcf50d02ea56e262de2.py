import torch
import torch.nn as nn
import triton
import triton.language as tl


# Conv1d forward (NCHW), fp32.
#   out[n, oc, po] = bias[oc] + sum_{ic} sum_{k} weight[oc, ic, k]
#                                     * x[n, ic, po*stride - padding + k*dilation]
# One program per (n, oc). For each po tile, accumulate the inner (ic,k) product
# in a single fp32 vector (tl.sum over a [BK,BN] fp32 product) and add the fp32
# bias in-register before the single fp32 store -- no intermediate fp16 anywhere.
# All tl.arange uses Python literals (this NPU Triton requires that); the
# accumulator is fp32 (the reference output is fp32).


@triton.jit
def _conv1d_fwd(
    x_ptr,          # [N, IC, W]
    w_ptr,          # [OC, IC, KRED]
    b_ptr,          # [OC]
    out_ptr,        # [N, OC, PO]
    params,         # [6] float32: stride, dilation, padding, IC, KRED, PO
    n_oc, n_ic, n_k,
    n_po, n_w,
    KRED,
    BLOCK_PO,
):
    pid_n = tl.program_id(0)
    pid_oc = tl.program_id(1)

    stride = tl.load(params + 0).to(tl.int32)
    dilation = tl.load(params + 1).to(tl.int32)
    padding = tl.load(params + 2).to(tl.int32)
    IC = tl.load(params + 3).to(tl.int32)
    KRED = tl.load(params + 4).to(tl.int32)
    PO = tl.load(params + 5).to(tl.int32)

    n = pid_n
    oc = pid_oc

    po0 = tl.arange(0, 64)
    po0v = po0 < PO

    bias = tl.load(b_ptr + oc).to(tl.float32)

    xrow = x_ptr + n * (n_ic * n_w)
    wrow = w_ptr + oc * n_k

    for po_start in tl.range(0, PO, BLOCK_PO):
        po = po_start + po0
        po_v = po < PO
        po32 = po.to(tl.int32)

        acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.range(0, IC * KRED):
            ic = k // KRED
            kk = k % KRED
            wv = tl.load(wrow + k)
            pos = po32 * stride - padding + kk * dilation
            xv = tl.load(
                xrow + ic * n_w + pos,
                mask=po_v & (pos >= 0) & (pos < n_w),
                other=0.0,
            ).to(tl.float32)
            acc += wv * xv

        tl.store(out_ptr + n * (n_oc * n_po) + oc * n_po + po, acc + bias, mask=po_v)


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
            [float(stride), float(dilation), float(padding), float(IC), float(KRED), float(PO)],
            dtype=torch.float32, device=x.device,
        )

        BLOCK_PO = 64
        grid = (N, OC)
        _conv1d_fwd[grid](
            x, weight, bias, out, params,
            OC, IC, IC * KRED, PO, W,
            KRED,
            BLOCK_PO,
        )
        return out
