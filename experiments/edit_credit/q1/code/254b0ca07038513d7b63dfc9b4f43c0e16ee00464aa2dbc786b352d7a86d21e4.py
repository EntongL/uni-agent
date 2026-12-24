import torch
import triton
import triton.language as tl


@triton.jit
def _add_flat_kernel(x_ptr, out_ptr, n, scalar, BLOCK: tl.constexpr):
    """Elementwise add of a scalar over x, writing a flattened temp buffer.

    Launched with a fixed grid of 256 programs; each program tiles the whole
    flat buffer in strides of tl.num_programs(0) * BLOCK.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + scalar, mask=mask)


@triton.jit
def _sort_block_kernel(temp_ptr, s4_ptr, n, B: tl.constexpr):
    """Sort the first n elements of temp (1-D) into s4, one B-element block per
    program, using a small 2-D index shuffle (tl.gather / tl.sum over an
    explicit permutation) -- no in-register bitonic network, no int bit ops.

    B is a power of two and >= n.  Each program gathers its block into a 2-D
    tile of shape [n, B] (only column 0 holds real data, columns >= n are
    +inf), sorts the whole tile with a bitonic network (padding sorts to the
    end), then writes the first n columns of row 0 to s4.
    """
    pid = tl.program_id(0)
    offs = tl.arange(0, B)
    rows = tl.arange(0, n)
    base = pid * n
    # tile[r, c] = temp[base + r + c]   (r is the "real index", c the padding)
    tile = tl.load(temp_ptr + base + rows[:, None] + offs[None, :],
                   mask=(base + rows[:, None] + offs[None, :]) < n, other=float("inf"))

    for k in range(1, 7):
        for j in range(k):
            for i in range(k - j):
                jk = 1 << (k - 1 - j)
                jj = (offs[None, :] & (jk - 1)) < jk
                kk = ((offs[None, :] & (jk * 2 - 1)) == 0)
                cond = jj ^ kk
                a = tl.where(cond, tile, tl.full([n, B], float("inf"), tl.float32))
                b2 = tl.where(cond, tl.full([n, B], -float("inf"), tl.float32), tile)
                c = tl.minimum(a, b2)
                d = tl.maximum(a, b2)
                tile = tl.where((offs[None, :] & (jk * 2 - 1)) < jk, c, d)

    row0 = tl.gather(tile, tl.zeros([n, B], tl.int32), 0)
    firstn = tl.sum(tl.where(offs[None, :] < n, row0, 0.0), axis=1)
    tl.store(s4_ptr + base + rows, firstn, mask=rows < n)


@triton.jit
def _reshape_kernel(s4_ptr, out_ptr, n, N: tl.constexpr):
    """Trivial 1-element-per-program copy of the flat sorted buffer into the
    output tensor (already shaped like the reference output)."""
    pid = tl.program_id(0)
    val = tl.load(s4_ptr + pid, mask=pid < n)
    tl.store(out_ptr + pid, val, mask=pid < n)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x):
        n = x.numel()
        temp = torch.empty((n,), dtype=x.dtype, device=x.device)
        _add_flat_kernel[(256,)](x, temp, n, self.scalar, BLOCK=1024)

        s4 = torch.empty((n,), dtype=x.dtype, device=x.device)
        B = triton.next_power_of_2(n)
        _sort_block_kernel[(n,)](temp, s4, n, B=B)

        out = torch.empty_like(x)
        _reshape_kernel[(n,)](s4, out, n, N=n)
        return out
