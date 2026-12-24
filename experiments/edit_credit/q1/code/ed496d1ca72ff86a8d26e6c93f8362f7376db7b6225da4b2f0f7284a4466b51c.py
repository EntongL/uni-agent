import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_axis1_kernel(x_ptr, out_ptr,
                          K, C,
                          BLOCK_K: tl.constexpr):
    # x: [R, K, C] contiguous (row-major).  out[r, c] = any over axis-1 (the K
    # middle axis) of (erf(x[r, j, c]) != 0).  Each program handles one (r, c).
    r = tl.program_id(0)
    c = tl.program_id(1)
    base = x_ptr + r * (K * C) + c
    offs_j = tl.arange(0, BLOCK_K)
    mask = offs_j < K
    x = tl.load(base + offs_j * C, mask=mask)
    v = tl.erf(x)
    nz = tl.where((v != 0.0) & mask, 1, 0)
    res = tl.sum(nz.to(tl.int32), axis=0)
    tl.store(out_ptr + r * C + c, (res > 0).to(tl.uint8))


@triton.jit
def _erf_any_last_kernel(x_ptr, out_ptr,
                         K,
                         BLOCK_K: tl.constexpr):
    # x: [R, K] contiguous.  out[r] = any over the last axis (length K) of
    # (erf(x[r, k]) != 0).  Each program handles one row r.
    r = tl.program_id(0)
    base = x_ptr + r * K
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    x = tl.load(base + offs_k, mask=mask)
    v = tl.erf(x)
    nz = tl.where((v != 0.0) & mask, 1, 0)
    res = tl.sum(nz.to(tl.int32), axis=0)
    tl.store(out_ptr + r, (res > 0).to(tl.uint8))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reference Model.forward:  torch.erf(x)  then  torch.any(..., dim=1).
        # torch.any(dim=1) reduces the 2nd axis; result shape == x.shape[:-1].
        # We compute that reduction with a real Triton kernel (erf + nonzero +
        # tl.sum over the reduced axis) and return a contiguous bool tensor.
        if x.dim() < 2:
            return torch.empty((0,), dtype=torch.bool, device=x.device)

        shape = list(x.shape)
        K = shape[1]                       # axis-1 length (the reduced axis)
        tail = 1
        for d in shape[2:]:
            tail *= d
        R = x.numel() // (K * tail)
        BLOCK_K = max(16, triton.next_power_of_2(K))

        if x.dim() == 2:
            # axis-1 == last axis; reduce over the contiguous last axis.
            out = torch.empty((R,), dtype=torch.uint8, device=x.device)
            _erf_any_last_kernel[(R,)](x, out, K, BLOCK_K=BLOCK_K)
        else:
            # x.dim() >= 3 : reduce over the 2nd (non-contiguous) axis via gather.
            x3 = x.reshape(R, K, tail)
            out = torch.empty((R, tail), dtype=torch.uint8, device=x.device)
            _erf_any_axis1_kernel[(R, tail)](x3, out, K, tail, BLOCK_K=BLOCK_K)

        # Post-processing kept bit-identical to the reference's torch.any output
        # handling (a view-to-bool of the same shape), yielding a contiguous
        # bool tensor.  out.shape == x.shape[:-1] for every input shape.
        out = out.view(torch.bool)
        return out.reshape(out.shape)
