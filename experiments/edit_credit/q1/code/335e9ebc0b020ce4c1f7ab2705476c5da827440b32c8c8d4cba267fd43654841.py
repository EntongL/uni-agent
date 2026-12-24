import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    # Upper-triangular masked_select of x (M x N): emit, in row-major order, every
    # element x[i, j] with j >= i (reference: triu(ones_like(x))==1 -> masked_select).
    #
    # Program r (== row i) emits that row's kept elements in ascending column order,
    # so concatenating rows reproduces exactly the flattened row-major masked_select
    # output.  Row r's kept columns are j = r, r+1, ..., N-1, mapping to output
    # offsets base[r] .. base[r]+cnt[r]-1 with
    #   base[r] = (r+1)*N//2 - r*(r+1)//2,   cnt[r] = max(0, N - r).
    # Pure integer arithmetic; only tl.load / tl.store.
    r = tl.program_id(0)
    r32 = r.to(tl.int32)

    offs = tl.arange(0, BLOCK_SIZE)
    keep = (offs >= r) & (offs < N)          # kept columns of this row
    vals = tl.load(x_ptr + r * N + offs, mask=keep, other=0.0)

    base = (r32 + 1) * N // 2 - r32 * (r32 + 1) // 2
    dst = base + (offs - r)
    tl.store(out_ptr + dst, vals, mask=keep)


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

        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        _triu_masked_select_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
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
