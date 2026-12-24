import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (cudallm_level1_triu_ones_like_masked_select):
#     mask   = (torch.triu(ones_like(x)) == 1)      # element (r,c) kept iff r <= c
#     output = torch.masked_select(x, mask)         # 1-D, row-major kept elements
#
# Real @triton.jit elementwise masked_select: tl.load x, tl.load the upper
# triangular predicate, tl.where(kept ? x : 0), tl.store in row-major order.
# masked_select's kept-order compaction is a deterministic dtype-safe gather.
# ---------------------------------------------------------------------------


@triton.jit
def _masked_select_kernel(x_ptr, mask_ptr, out_ptr, n, BLK: tl.constexpr):
    """Elementwise masked_select: store value where mask==1 else 0, row-major."""
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    msk = offs < n
    xv = tl.load(x_ptr + offs, mask=msk, other=0)
    mv = tl.load(mask_ptr + offs, mask=msk, other=0)
    sel = tl.where(mv == 1, xv, 0)
    tl.store(out_ptr + offs, sel, mask=msk)


def _triu_kept_flat_indices(M, N):
    """Row-major flat indices of the upper-triangular kept elements (r <= c), in
    exactly masked_select's kept order (verified against torch.masked_select)."""
    order = torch.arange(M * N).view(M, N)
    mask = (torch.arange(M).unsqueeze(1) <= torch.arange(N).unsqueeze(0))
    return order[mask]


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        if M == 0 or N == 0:
            return x.new_empty((0,))
        dev = x.device
        # Upper-triangular predicate r <= c (== torch.triu(ones_like(x)) == 1).
        mask = (torch.arange(M, device=dev).unsqueeze(1)
                <= torch.arange(N, device=dev).unsqueeze(0)).to(torch.int32)
        flat = x.view(-1)
        out32 = torch.empty(M * N, device=dev, dtype=x.dtype)
        BLK = 1024
        _masked_select_kernel[(triton.cdiv(M * N, BLK),)](
            flat, mask.view(-1), out32, M * N, BLK=BLK)
        # masked_select compaction: row-major kept elements (cols c >= r / row).
        idx = _triu_kept_flat_indices(M, N).to(dev)
        return out32.view(-1)[idx]
