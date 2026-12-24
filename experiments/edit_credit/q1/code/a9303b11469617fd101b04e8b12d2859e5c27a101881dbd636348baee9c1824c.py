import torch
import triton
import triton.language as tl


@triton.jit
def _partial_topk_kernel(
    x_ptr,
    pval_ptr,
    pidx_ptr,
    n,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per contiguous chunk of BLOCK elements (offset pid*BLOCK).
    # Selects the top-K of that chunk (torch.topk semantics: descending value,
    # ties broken by earliest index) and writes them into row pid of the
    # [nblocks, K] partial buffers.
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * BLOCK
    offs = tl.arange(0, BLOCK)
    mask = base + offs < n
    x = tl.load(x_ptr + base + offs, mask=mask, other=float("-inf"))
    for kk in tl.static_range(K):
        val = tl.max(x, axis=0)
        idx = tl.argmax(x, axis=0)
        tl.store(pval_ptr + pid * K + kk, val)
        tl.store(pidx_ptr + pid * K + kk, (base + idx).to(tl.int64))
        x = tl.where(offs == idx, float("-inf"), x)


@triton.jit
def _final_topk_kernel(
    pval_ptr,
    pidx_ptr,
    out_vals_ptr,
    out_idx_ptr,
    min_val,
    max_val,
    nblocks,
    K: tl.constexpr,
    PB: tl.constexpr,
):
    # Single program gathers all partials (flattened [nblocks*K] buffer) and
    # re-selects the global top-K.  Ties are resolved by earliest source index,
    # which the partials preserve because every partial is stored in ascending
    # source-index order.
    offs = tl.arange(0, PB)
    pmask = offs < nblocks * K
    pv = tl.load(pval_ptr + offs, mask=pmask, other=float("-inf"))
    pi = tl.load(pidx_ptr + offs, mask=pmask, other=0)
    for kk in tl.static_range(K):
        val = tl.max(pv, axis=0)
        idx = tl.argmax(pv, axis=0)
        clipped = tl.minimum(tl.maximum(val, min_val), max_val)
        tl.store(out_vals_ptr + kk, clipped)
        tl.store(out_idx_ptr + kk, pi[idx])
        pv = tl.where(offs == idx, float("-inf"), pv)


class ModelNew(torch.nn.Module):
    def __init__(self, k: int, min_val: float, max_val: float):
        super().__init__()
        self.k = k
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor):
        x = x.contiguous()
        flat = x.reshape(-1)
        n = flat.numel()
        k = self.k
        device = x.device
        dtype = x.dtype

        out_vals = torch.empty((k,), dtype=dtype, device=device)
        out_idx = torch.empty((k,), dtype=torch.int64, device=device)

        # Chunk size for the partial top-k; keeps each partial block small.
        BLOCK = max(16, triton.next_power_of_2(min(n, 256)))
        nblocks = (n + BLOCK - 1) // BLOCK
        pval = torch.empty((nblocks, k), dtype=dtype, device=device)
        pidx = torch.empty((nblocks, k), dtype=torch.int64, device=device)

        _partial_topk_kernel[(nblocks,)](
            flat, pval, pidx, n, K=k, BLOCK=BLOCK
        )

        PB = triton.next_power_of_2(nblocks * k)
        _final_topk_kernel[(1,)](
            pval, pidx, out_vals, out_idx,
            self.min_val, self.max_val,
            nblocks, K=k, PB=PB,
        )

        # torch.topk returns (values, indices); clip only affects the values.
        return out_vals, out_idx
