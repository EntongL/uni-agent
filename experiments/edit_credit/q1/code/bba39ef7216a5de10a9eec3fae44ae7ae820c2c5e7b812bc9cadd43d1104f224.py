import torch
import torch.nn as nn
import triton
import triton.language as tl


# Conv1d forward (NCHW):
#   out[n, oc, po] = bias[oc] + sum_{ic} sum_{k} weight[oc, ic, k] * x[n, ic, (po*stride - padding) + k*dilation]
# Implemented as an im2col GEMM:  acc[m,n] = sum_k X[m,k] * W[k,n], K = IC*KRED.
# Split-K over the K dim; only the pid_k==0 program adds the bias (single write,
# no atomics). All tile index vectors are built with tl.broadcast_to (rank-1
# broadcasts in this NPU Triton dialect are unreliable). tl.arange block sizes are
# Python literals and never fed by a runtime param.


@triton.jit
def _conv1d_fwd(
    x_ptr,          # [N, IC, W]
    w_ptr,          # [OC, IC, KRED]
    b_ptr,          # [OC]
    out_ptr,        # [N, OC, PO]
    params,         # [6] float32: stride, dilation, padding, IC, KRED, PO
    n_oc, n_ic, n_k,
    n_po, n_w,
    BM, BN, BK,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    stride = tl.load(params + 0)
    dilation = tl.load(params + 1)
    padding = tl.load(params + 2)
    IC = tl.load(params + 3).to(tl.int32)
    KRED = tl.load(params + 4).to(tl.int32)
    PO = tl.load(params + 5).to(tl.int32)

    offs_m = tl.broadcast_to(pid_m * BM + tl.arange(0, 64), (32, 64))
    offs_n = tl.broadcast_to(pid_n * BN + tl.arange(0, 64), (32, 64))
    m_mask = tl.broadcast_to(offs_m < n_oc, (32, 64))
    n_mask = tl.broadcast_to(offs_n < n_po, (32, 64))

    k_offs = tl.broadcast_to(pid_k * BK + tl.arange(0, 32), (32, 64))
    ic_offs = k_offs // KRED
    kidx_offs = k_offs % KRED
    k_mask = k_offs < n_k

    # weight tile W[k,n] = w_ptr[oc=m, ic, k]
    w_ptrs = w_ptr + ic_offs * (n_oc * n_w) + offs_n * n_w + kidx_offs
    wt = tl.load(w_ptrs, mask=k_mask & n_mask, other=0.0)

    # x tile X[m,k] = x_ptr[n, ic, pos]
    pos = offs_m * stride - padding + kidx_offs * dilation
    x_ptrs = x_ptr + ic_offs * (n_w * n_oc) + offs_m * n_oc + pos
    x_mask = k_mask & m_mask & (pos >= 0) & (pos < n_w)
    xt = tl.load(x_ptrs, mask=x_mask, other=0.0)

    acc = tl.dot(xt, wt)  # [BM, BN]

    if pid_k == 0:
        bvec = tl.load(b_ptr + offs_m, mask=m_mask, other=0.0)
        acc += bvec

    out_ptrs = out_ptr + offs_m * n_po + offs_n
    tl.store(out_ptrs, acc, mask=m_mask & n_mask)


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

        BM = 64
        BN = 64
        BK = 32
        n_k = IC * KRED

        grid = (triton.cdiv(OC, BM), triton.cdiv(N, BN), triton.cdiv(n_k, BK))
        _conv1d_fwd[grid](
            x, weight, bias, out, params,
            OC, IC, n_k, PO, W,
            BM, BN, BK,
        )
        return out
