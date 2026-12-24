import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(
    x_ptr,          # in : *f32, shape [M, K, N] (x.dim0, x.dim1, x.dim2)
    out_ptr,        # out: *f32, shape [M, K]
    M, K, N,
    BLK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid // K
    k = pid % K

    base = x_ptr + (m * K + k) * N
    offs = tl.arange(0, BLK_N)
    mask = offs < N

    acc = tl.full((BLK_N,), 1.0, tl.float32)
    for start in tl.range(0, N, BLK_N):
        idx = start + offs
        msk = idx < N
        val = tl.load(base + idx, mask=msk, other=1.0)
        acc = tl.where(msk, acc * val, acc)

    # acc[j] = prod_i x[m, k, j]; element (m, k) is acc[k]
    elem = tl.sum(tl.where(offs == k, acc, 0.0))

    ok = k <= m
    out_idx = m * K + k
    out_val = tl.where(ok, elem, 0.0)
    tl.store(out_ptr + out_idx, out_val)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, K, N = x.shape
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)
        BLK_N = 128
        _prod_tril_kernel[(M * K,)](x, out, M, K, N, BLK_N=BLK_N)
        return out
