import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, M, N, ROWS_PER_TILE,
                               BLOCK_SIZE: tl.constexpr):
    # Upper-triangular masked_select of x (M x N): emit, in row-major order, every
    # element x[i, j] with j >= i (reference: triu(ones_like(x))==1 -> masked_select).
    #
    # Program t owns a contiguous block of ROWS_PER_TILE rows [r0, r1).  Flattening
    # those rows (row-major) the kept elements (j >= i) are compacted by an inclusive
    # cumsum into the program's own contiguous output span
    #   [base[r0], base[r1])   where base[r] = (r+1)*N//2 - r*(r+1)//2
    # so element k (kept rank within the tile) -> out[base[r0] + k].  Every store is
    # in-tile and bounded (no OOB, no shared cursor, no atomics); only tl.load /
    # tl.store.  M is a multiple of ROWS_PER_TILE (rows_per_tile = 2^k divides M),
    # so the tile is always full and no tail-row padding is needed.
    pid = tl.program_id(0)
    r0 = pid * ROWS_PER_TILE
    r1 = r0 + ROWS_PER_TILE

    offs = tl.arange(0, BLOCK_SIZE)
    inb = offs < (ROWS_PER_TILE * N)
    rr = offs // N
    jj = offs % N
    keep = (jj >= rr) & inb
    vals = tl.load(x_ptr + (r0 + rr) * N + jj, mask=inb, other=0.0)

    base_r0 = (r0 + 1) * N // 2 - r0 * (r0 + 1) // 2
    base_r1 = (r1 + 1) * N // 2 - r1 * (r1 + 1) // 2
    span = base_r1 - base_r0

    pref = tl.cumsum(keep.to(tl.int32), axis=0)
    dst_off = tl.where(keep.to(tl.int32), pref - 1, 0)
    tl.store(out_ptr + base_r0 + dst_off, vals, mask=keep)


def _upper_count(M, N):
    # number of (i, j) with 0 <= i < M, 0 <= j < N, j >= i
    if N <= M:
        return M * (N + 1) // 2 - (M - N) * (M - N + 1) // 2
    return N * (N + 1) // 2 + (M - N) * N


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]
        K = _upper_count(M, N)
        out = torch.empty(K, device=dev, dtype=x.dtype)
        if K == 0:
            return out

        # ROWS_PER_TILE = 2^k dividing M (power-of-2 row count), so no tail pad.
        rpow = 1
        while (rpow * 2) <= M and (rpow * 2) % 2 == 0:
            rpow *= 2
        if rpow < 8:
            rpow = 1
        ROWS_PER_TILE = max(1, rpow)
        if (M % ROWS_PER_TILE) != 0:
            ROWS_PER_TILE = 1
        BLOCK_SIZE = ROWS_PER_TILE * N
        NUM_PROG = M // ROWS_PER_TILE
        _triu_masked_select_kernel[(NUM_PROG,)](
            x, out, M, N, ROWS_PER_TILE, BLOCK_SIZE=BLOCK_SIZE
        )
        return out


if __name__ == "__main__":
    def check(M, N):
        m = ModelNew()
        x = torch.randn(M, N)
        out = m(x)
        mask = torch.triu(torch.ones_like(x)) == 1
        ref = torch.masked_select(x, mask)
        ok = (out.shape == ref.shape) and torch.equal(out, ref)
        print(M, N, "K=", ref.numel(), "ok=", ok)
        return ok

    for (M, N) in [(64, 128), (128, 64), (1, 1), (1, 7), (7, 1), (3, 3),
                   (5, 5), (4, 4), (64, 64), (100, 100), (65, 128), (128, 65),
                   (2, 3), (3, 2), (17, 17), (18, 18), (99, 100), (100, 99)]:
        assert check(M, N)
    print("ALL OK")
