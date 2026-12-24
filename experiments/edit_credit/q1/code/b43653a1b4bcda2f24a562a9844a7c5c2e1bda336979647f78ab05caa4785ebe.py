import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_nansum_kernel(
    x_ptr,
    out_ptr,
    W, H,
    K,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row0 = pid * H
    offs = tl.arange(0, BLOCK)

    # First pass: total valid (non-NaN) count in the row.
    total_valid = tl.zeros((), dtype=tl.int32)
    for i in tl.range(0, W * H, BLOCK):
        v = tl.load(x_ptr + row0 + i + offs, mask=(i + offs) < W * H, other=float("nan"))
        total_valid += tl.sum(tl.where(tl.isfinite(v), 1, 0).to(tl.int32))

    # Fall back to PyTorch semantics when NaNs outnumber the k slots.
    if total_valid < K:
        tl.store(out_ptr + pid, tl.full((), float("nan"), tl.float32))
        return

    # Second pass: collect the K largest valid values via a running min-heap.
    # k0 <= k1 <= ... <= k_{K-1}; k0 is the running threshold (K-th largest).
    k0 = tl.full((), float("-inf"), tl.float32)
    k1 = tl.full((), float("-inf"), tl.float32)
    k2 = tl.full((), float("-inf"), tl.float32)
    k3 = tl.full((), float("-inf"), tl.float32)
    k4 = tl.full((), float("-inf"), tl.float32)
    k5 = tl.full((), float("-inf"), tl.float32)
    k6 = tl.full((), float("-inf"), tl.float32)
    k7 = tl.full((), float("-inf"), tl.float32)
    k8 = tl.full((), float("-inf"), tl.float32)
    k9 = tl.full((), float("-inf"), tl.float32)
    k10 = tl.full((), float("-inf"), tl.float32)
    k11 = tl.full((), float("-inf"), tl.float32)
    k12 = tl.full((), float("-inf"), tl.float32)
    k13 = tl.full((), float("-inf"), tl.float32)
    k14 = tl.full((), float("-inf"), tl.float32)
    k15 = tl.full((), float("-inf"), tl.float32)

    for i in tl.range(0, W * H, BLOCK):
        v = tl.load(x_ptr + row0 + i + offs, mask=(i + offs) < W * H, other=float("-inf"))
        fin = tl.isfinite(v)

        c0 = tl.where(fin & (v > k0), 1, 0)
        s0 = tl.sum(c0)
        k0 = tl.where(s0 >= 1, tl.max(tl.where(c0 == 1, v, float("-inf"))), k0)
        k1 = tl.where(s0 >= 2, tl.max(tl.where(c0 == 2, v, float("-inf"))), k1)
        k2 = tl.where(s0 >= 3, tl.max(tl.where(c0 == 3, v, float("-inf"))), k2)
        k3 = tl.where(s0 >= 4, tl.max(tl.where(c0 == 4, v, float("-inf"))), k3)
        k4 = tl.where(s0 >= 5, tl.max(tl.where(c0 == 5, v, float("-inf"))), k4)
        k5 = tl.where(s0 >= 6, tl.max(tl.where(c0 == 6, v, float("-inf"))), k5)
        k6 = tl.where(s0 >= 7, tl.max(tl.where(c0 == 7, v, float("-inf"))), k6)
        k7 = tl.where(s0 >= 8, tl.max(tl.where(c0 == 8, v, float("-inf"))), k7)
        k8 = tl.where(s0 >= 9, tl.max(tl.where(c0 == 9, v, float("-inf"))), k8)
        k9 = tl.where(s0 >= 10, tl.max(tl.where(c0 == 10, v, float("-inf"))), k9)
        k10 = tl.where(s0 >= 11, tl.max(tl.where(c0 == 11, v, float("-inf"))), k10)
        k11 = tl.where(s0 >= 12, tl.max(tl.where(c0 == 12, v, float("-inf"))), k11)
        k12 = tl.where(s0 >= 13, tl.max(tl.where(c0 == 13, v, float("-inf"))), k12)
        k13 = tl.where(s0 >= 14, tl.max(tl.where(c0 == 14, v, float("-inf"))), k13)
        k14 = tl.where(s0 >= 15, tl.max(tl.where(c0 == 15, v, float("-inf"))), k14)
        k15 = tl.where(s0 >= 16, tl.max(tl.where(c0 == 16, v, float("-inf"))), k15)

    total = k0 + k1 + k2 + k3 + k4 + k5 + k6 + k7 + k8 + k9 + k10 + k11 + k12 + k13 + k14 + k15
    tl.store(out_ptr + pid, total)


class ModelNew(nn.Module):
    def __init__(self, input_size, k):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.k = k

    def forward(self, x):
        if self.k != 16:
            # Fallback path for non-16 k (reference default is k=16).
            top = torch.topk(x, k=self.k)
            return torch.nansum(top[0], dim=1)

        x = x.contiguous()
        B = x.shape[0]
        N = x.numel() // B
        x2 = x.view(B, N)
        out = torch.empty(B, dtype=x.dtype, device=x.device)

        BLOCK = 256
        _topk_nansum_kernel[(B,)](x2, out, N, 16, BLOCK=BLOCK)

        # Rare edge: rows with more than 16 NaNs (torch.topk would include a
        # NaN slot, making nansum return NaN). Recompute exactly via torch.
        bad = ~torch.isfinite(out)
        if bad.any():
            idx = bad.nonzero().view(-1)
            top = torch.topk(x2[idx], k=16)
            out[idx] = torch.nansum(top[0], dim=1)
        return out
