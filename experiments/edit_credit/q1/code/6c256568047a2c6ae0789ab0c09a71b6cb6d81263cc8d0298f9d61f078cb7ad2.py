import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(
    x_ptr, out_ptr,
    M, N,
    NUM_PROG, NUM_TILES,
    BLOCK_SIZE: tl.constexpr,
):
    # Row-major upper-triangular masked_select of x (M x N), col >= row.
    # Fixed grid of NUM_PROG programs; each loops over its share of row tiles.
    # A row tile [t0, t1) of consecutive linear elements is reduced to its
    # contiguous kept subsequence and written to the running compaction cursor.

    pid = tl.program_id(0)
    cursor = tl.zeros((), dtype=tl.int32)

    for base in range(pid, NUM_TILES, NUM_PROG):
        t0 = base * BLOCK_SIZE
        offs = t0 + tl.arange(0, BLOCK_SIZE)
        inb = offs < (M * N)
        i = offs // N
        j = offs % N
        keep = (j >= i) & inb
        vals = tl.load(x_ptr + offs, mask=keep, other=0.0)

        # inclusive prefix sum of keep over the in-bounds prefix => per-elt dst offset
        pref = tl.cumsum(keep.to(tl.int32), axis=0)
        inb32 = inb.to(tl.int32)
        # for in-bounds elts, pref counts kept so far (<= keep); dst = pref - 1 + (keep?1:0)
        dst_off = pref - 1 + keep.to(tl.int32)
        # clamp to valid non-negative range for masked-out (oob) lanes
        dst_off = tl.where(inb32, dst_off, 0)
        stmask = keep & (dst_off >= 0) & (dst_off < BLOCK_SIZE)
        tl.store(out_ptr + cursor + dst_off, vals, mask=stmask)

        cursor += tl.sum(keep.to(tl.int32), axis=0)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        total = M * N

        # total kept = number of (i, j) with 0<=i<M, i<=j<N  (upper-triangular count)
        n0 = max(0, N - 1)
        total_kept = M * (N + 1) // 2 - (M - 1) * M // 2

        out = torch.empty(total_kept, device=dev, dtype=x.dtype)

        BLOCK_SIZE = 1024
        NUM_TILES = triton.cdiv(total, BLOCK_SIZE)
        NUM_PROG = min(256, max(1, NUM_TILES))

        _triu_masked_select_kernel[(NUM_PROG,)](
            x, out, M, N, NUM_PROG, NUM_TILES, BLOCK_SIZE=BLOCK_SIZE
        )
        return out


if __name__ == "__main__":
    m = ModelNew()
    x = torch.randn(64, 128)
    out = m(x)
    mask = torch.triu(torch.ones_like(x)) == 1
    ref_out = torch.masked_select(x, mask)
    print("shape", tuple(out.shape), tuple(ref_out.shape))
    print("equal", torch.equal(out, ref_out))
