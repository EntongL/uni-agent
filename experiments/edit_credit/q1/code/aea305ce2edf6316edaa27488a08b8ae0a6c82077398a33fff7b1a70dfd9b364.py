import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(
    x_ptr, out_ptr, base_ptr,
    N,  # number of columns
    M,  # number of rows
    BLOCK_SIZE: tl.constexpr,
):
    # Program r processes row r of x (length N). For kept cols j >= r it loads
    # x[r, j] and stores into out[base[r] + (j - r)].
    r = tl.program_id(0)
    base_r = tl.load(base_ptr + r)
    offs = tl.arange(0, BLOCK_SIZE)
    keep = (offs >= r) & (offs < N)
    vals = tl.load(x_ptr + r * N + offs, mask=keep, other=0.0)
    tl.store(out_ptr + base_r + (offs - r), vals, mask=keep)


def _compute_counts(M, N):
    # number of kept (col >= row) elements per row
    counts = []
    for i in range(M):
        counts.append(N - i if N > i else 0)
    return counts


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        x = x.contiguous()
        M, N = x.shape[0], x.shape[1]

        counts = _compute_counts(M, N)
        out_len = sum(counts)
        out = torch.empty(out_len, device=dev, dtype=x.dtype)

        # base[r] = number of kept elements in rows [0, r) = exclusive prefix of counts
        c = torch.tensor(counts, device=dev, dtype=torch.int64)
        if M > 1:
            base = torch.cat([torch.zeros(1, device=dev, dtype=torch.int64),
                              torch.cumsum(c, 0) - c])
        else:
            base = torch.zeros(1, device=dev, dtype=torch.int64)

        if out_len == 0:
            return out

        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        grid = (M,)
        _triu_masked_select_kernel[grid](x, out, base, N, M, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    m = ModelNew()
    x = torch.randn(64, 128)
    out = m(x)
    mask = torch.triu(torch.ones_like(x)) == 1
    ref_out = torch.masked_select(x, mask)
    print("shape", out.shape, ref_out.shape)
    print("equal", torch.equal(out, ref_out))
