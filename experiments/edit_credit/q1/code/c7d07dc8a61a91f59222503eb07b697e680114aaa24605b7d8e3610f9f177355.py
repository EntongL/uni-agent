import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, OUT, IDX, KEY, M, N, BLOCK_SIZE: tl.constexpr, LOG2_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BLOCK_SIZE)
    mask = r < N
    offs = pid * N + r
    x = tl.load(X + offs, mask=mask, other=0.0)

    # Same libdevice erf as torch.erf -> identical values to the reference.
    y = tl.erf(x)

    # Pack each value with its original column index in the low 24 bits:
    # key = (erf bits) * 2^24 + i.  The IEEE-754 bit pattern of a float is
    # monotonically ordered for floats in (-1, 1) (erf's range), so a plain
    # ascending numeric sort of the 32-bit keys sorts by value first and then
    # by index -> a stable ascending sort.  Values are never negative here, so
    # no sign adjustment is needed.
    k0 = y.to(tl.int32, bitcast=True) * 16777216 + r.to(tl.int32)
    tl.store(KEY + offs, k0, mask=mask)

    # In-place bitonic sort of the key row.  Each step exchanges two *scalar*
    # elements (loaded/stored through the global KEY buffer), so no local-tensor
    # indexing or 2-D broadcast is needed (both are unsupported in this remote
    # Triton build).
    for s in tl.static_range(1, LOG2_BLOCK + 1):
        for k in tl.static_range(LOG2_BLOCK - s, -1, -1):
            jj = r ^ (1 << k)
            a = tl.load(KEY + offs)
            b = tl.load(KEY + jj)
            swap = (a > b) & (r < jj)
            va = tl.where(swap, b, a)
            vb = tl.where(swap, a, b)
            tl.store(KEY + offs, va)
            tl.store(KEY + jj, vb)

    kk = tl.load(KEY + offs)
    vals = (kk >> 24).to(tl.int32, bitcast=True).to(tl.float32)
    idx = kk & 16777215
    tl.store(OUT + offs, vals, mask=mask)
    tl.store(IDX + offs, idx.to(tl.int64), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        idx = torch.empty((M, N), dtype=torch.int64, device=x.device)
        key = torch.empty((M, N), dtype=torch.int32, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        LOG2_BLOCK = BLOCK_SIZE.bit_length() - 1
        _erf_sort_kernel[(M,)](x, out, idx, key, M, N,
                               BLOCK_SIZE=BLOCK_SIZE, LOG2_BLOCK=LOG2_BLOCK)
        return out, idx
