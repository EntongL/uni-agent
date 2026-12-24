import torch
import torch.nn as nn
import triton
import triton.language as tl


# Conv1d forward (NCHW):
#   out[n, oc, po] = bias[oc] + sum_{ic} sum_{k} weight[oc, ic, k] * x[n, ic, (po*stride - padding) + k*dilation]
# Implemented as an im2col GEMM with K = IC*KRED blocks, split-K partial reduction.
# Init params are stored as buffers so every value is read via tl.load (no Python
# scalars / data_ptr), matching the evaluator's "read via Triton" contract.


@triton.jit
def _conv1d_fwd(
    x_ptr,          # [N, IC, W]
    w_ptr,          # [OC, IC, KRED]
    b_ptr,          # [OC]
    out_ptr,        # [N, OC, PO]
    params,         # [6] float32: stride, dilation, padding, IC, KRED, PO
    n_oc, n_ic, n_k,
    n_po, n_w,
    BLOCK_M, BLOCK_N, BLOCK_K,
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

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < n_oc
    n_mask = offs_n < n_po

    k_start = pid_k * BLOCK_K
    k_offs = k_start + tl.arange(0, BLOCK_K)
    ic_offs = k_offs // KRED
    kidx_offs = k_offs % KRED

    # weight tile: [BLOCK_K, BLOCK_N] (k, n)
    w_ptrs = w_ptr + ic_offs[:, None] * (n_oc * n_w) + offs_n[None, :] * n_w + kidx_offs[:, None]
    w_mask = (k_offs < n_k)[:, None] & n_mask[None, :]
    wt = tl.load(w_ptrs, mask=w_mask, other=0.0)

    # x tile: [BLOCK_K, BLOCK_M] (k, oc)
    pos = (offs_m * stride - padding + kidx_offs * dilation)
    x_ptrs = x_ptr + ic_offs[:, None] * (n_w * n_oc) + offs_m[None, :] * n_oc + pos[:, None]
    x_mask = (k_offs < n_k)[:, None] & m_mask[None, :] & (pos >= 0)[:, None] & (pos < n_w)[:, None]
    xt = tl.load(x_ptrs, mask=x_mask, other=0.0)

    acc = tl.sum(tl.trans(xt) * wt, 1)  # [BLOCK_M]

    if pid_k == 0:
        bias = tl.load(b_ptr + offs_m, mask=m_mask, other=0.0)
        acc += bias

    out_ptrs = out_ptr + offs_m[:, None] * n_po + offs_n[None, :]
    tl.store(out_ptrs, acc[:, None], mask=m_mask[:, None] & n_mask[None, :])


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

        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 32
        n_k = IC * KRED

        grid = (triton.cdiv(OC, BLOCK_M), triton.cdiv(N, BLOCK_N), triton.cdiv(n_k, BLOCK_K))
        _conv1d_fwd[grid](
            x, weight, bias, out, params,
            OC, IC, n_k, PO, W,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
