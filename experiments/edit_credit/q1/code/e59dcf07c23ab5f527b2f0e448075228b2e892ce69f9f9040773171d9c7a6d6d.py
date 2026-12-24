import torch
import triton
import triton.language as tl


@triton.jit
def _sum_reduce_kernel(
    x_ptr, out_ptr,
    M, N,
    REDUCE_DIM,
    BLOCK_INNER: tl.constexpr,
    BLOCK_REDUCE: tl.constexpr,
):
    """Reduce a contiguous [M, N] tensor along REDUCE_DIM into a 1D out.
    REDUCE_DIM==0 -> out[N] (sum over M)
    REDUCE_DIM==1 -> out[M] (sum over N)
    Each program owns a BLOCK_INNER slice of the non-reduced axis and
    BLOCK_REDUCE rows/cols of the reduced axis; partial sums are combined
    with atomic_add across the programs that share a non-reduced index."""
    pid = tl.program_id(0)
    pid_r = tl.program_id(1)

    if REDUCE_DIM == 0:
        off = pid * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
        mask = off < N
        base_r = pid_r * BLOCK_REDUCE
        acc = tl.zeros((BLOCK_INNER,), dtype=x_ptr.dtype.element_ty)
        for rr in tl.static_range(BLOCK_REDUCE):
            row = base_r + rr
            row_ok = row < M
            ptr = x_ptr + row * N + off
            vals = tl.load(ptr, mask=(mask & row_ok), other=0.0)
            acc += vals
        tl.atomic_add(out_ptr + off, acc, mask=mask)
    else:
        off = pid * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
        mask = off < M
        base_r = pid_r * BLOCK_REDUCE
        acc = tl.zeros((BLOCK_INNER,), dtype=x_ptr.dtype.element_ty)
        for cc in tl.static_range(BLOCK_REDUCE):
            col = base_r + cc
            col_ok = col < N
            ptr = x_ptr + off * N + col
            vals = tl.load(ptr, mask=(mask & col_ok), other=0.0)
            acc += vals
        tl.atomic_add(out_ptr + off, acc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        dim = self.dim

        if dim == 0:
            inner_len = N
            reduce_len = M
        else:
            inner_len = M
            reduce_len = N

        # fresh, freshly-allocated contiguous buffer (mirrors reference clone)
        out = torch.zeros((inner_len,), device=x.device, dtype=x.dtype)

        # clamp the inner block to at most 256 lanes without min()/max()
        _bp = triton.next_power_of_2(inner_len)
        BLOCK_INNER = _bp if _bp < 256 else 256

        n_inner = triton.cdiv(inner_len, BLOCK_INNER)

        # chunk the reduced axis so the total program count stays modest
        target = 256
        _chunks = reduce_len // target
        _chunks = _chunks if _chunks >= 1 else 1
        _bp2 = triton.next_power_of_2(_chunks)
        BLOCK_REDUCE = _bp2 if _bp2 <= reduce_len else reduce_len
        n_reduce = triton.cdiv(reduce_len, BLOCK_REDUCE)
        grid = (n_inner, n_reduce)

        _sum_reduce_kernel[grid](
            x, out, M, N, dim,
            BLOCK_INNER=BLOCK_INNER, BLOCK_REDUCE=BLOCK_REDUCE,
        )

        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
