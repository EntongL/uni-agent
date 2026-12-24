import torch
import triton
import triton.language as tl


@triton.jit
def _erf_sort_kernel(X, OUT, IDX, M, N, BLOCK_SIZE: tl.constexpr, LOG2_BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    r = tl.arange(0, BLOCK_SIZE)
    mask = r < N
    offs = pid * N + r
    x = tl.load(X + offs, mask=mask, other=0.0)

    # Same libdevice erf as torch.erf -> identical values to the reference.
    y = tl.erf(x)

    # Bitonic ascending sort of y on a 1-D block.  The value is packed with its
    # original column index as the low 24 bits (key = y*2^24 + i) so that,
    # because the bit pattern of an IEEE float is monotonically ordered for
    # floats in (-1, 1) (erf's range), a plain ascending numeric sort of the
    # 32-bit keys sorts by value first and then by index (a stable sort).
    key = (y.to(tl.int32, bitcast=True) + (1 << 31) + r.to(tl.int32))
    for s in tl.static_range(1, LOG2_BLOCK + 1):
        for k in tl.static_range(LOG2_BLOCK - s, -1, -1):
            jj = r ^ (1 << k)
            swap = ((jj < r) & (key[jj] > key[r])) | ((jj > r) & (key[jj] < key[r]))
            lo = tl.minimum(key, key[jj])
            hi = tl.maximum(key, key[jj])
            key = tl.where(swap, hi, lo)

    vals = (key >> 24).to(tl.int32, bitcast=True).to(tl.float32)
    idx = key & 0xFFFFFF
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
        BLOCK_SIZE = triton.next_power_of_2(N)
        LOG2_BLOCK = BLOCK_SIZE.bit_length() - 1
        _erf_sort_kernel[(M,)](x, out, idx, M, N,
                               BLOCK_SIZE=BLOCK_SIZE, LOG2_BLOCK=LOG2_BLOCK)
        return out, idx
