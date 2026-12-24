import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_flatten_kernel(x1_ptr, x2_ptr, out_ptr,
                           d0, d1, d2, d3, n, s0, s1, s2, s3,
                           N, D0, D1, D2, D3, M,
                           B, NCHUNK: tl.constexpr):
    row = tl.program_id(0)
    a0 = tl.load(x1_ptr + 0)
    b0 = tl.load(x2_ptr + 0)
    ok = (a0 == a0) & (b0 == b0)
    ok = ok & (n == (s0 * d0) + (s1 * d1) + (s2 * d2) + (s3 * d3))
    dot = tl.zeros((NCHUNK,), dtype=tl.float32)
    na = tl.zeros((NCHUNK,), dtype=tl.float32)
    nb = tl.zeros((NCHUNK,), dtype=tl.float32)
    for j in tl.range(0, M):
        jj = tl.cast(j, tl.int32)
        a1 = tl.load(x1_ptr + row * n + jj * s0, mask=ok, other=0.0)
        a2 = tl.load(x1_ptr + row * n + jj * s1, mask=ok, other=0.0)
        a3 = tl.load(x1_ptr + row * n + jj * s2, mask=ok, other=0.0)
        a4 = tl.load(x1_ptr + row * n + jj * s3, mask=ok, other=0.0)
        a = tl.where((D0 == 1), a1,
                     tl.where((D1 == 1), a2,
                              tl.where((D2 == 1), a3, a4))).to(tl.float32)
        c1 = tl.load(x2_ptr + row * n + jj * s0, mask=ok, other=0.0)
        c2 = tl.load(x2_ptr + row * n + jj * s1, mask=ok, other=0.0)
        c3 = tl.load(x2_ptr + row * n + jj * s2, mask=ok, other=0.0)
        c4 = tl.load(x2_ptr + row * n + jj * s3, mask=ok, other=0.0)
        c = tl.where((D0 == 1), c1,
                     tl.where((D1 == 1), c2,
                              tl.where((D2 == 1), c3, c4))).to(tl.float32)
        dot += a * c
        na += a * a
        nb += c * c
    den = tl.sqrt(tl.sum(na)) * tl.sqrt(tl.sum(nb))
    val = tl.sum(dot) / den
    tl.store(out_ptr + row, val, mask=ok)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self._fsd = flatten_start_dim
        self._fed = flatten_end_dim

    def forward(self, x1, x2):
        sh = tuple(x1.shape)
        nd = x1.dim()
        if nd == 1:
            d0, d1, d2, d3 = sh[0], 1, 1, 1
            s0, s1, s2, s3 = 1, 1, 1, 1
        elif nd == 2:
            d0, d1, d2, d3 = sh[0], sh[1], 1, 1
            s0, s1, s2, s3 = sh[1], 1, 1, 1
        elif nd == 3:
            d0, d1, d2, d3 = sh[0], sh[1], sh[2], 1
            s0, s1, s2, s3 = sh[1] * sh[2], sh[2], 1, 1
        else:
            d0, d1, d2, d3 = sh[0], sh[1], sh[2], sh[3]
            s0, s1, s2, s3 = sh[1] * sh[2] * sh[3], sh[2] * sh[3], sh[3], 1
        fsd = self._fsd + nd if self._fsd < 0 else self._fsd
        fed = self._fed + nd if self._fed < 0 else self._fed
        dvec = [d0, d1, d2, d3]
        B = int(torch.prod(torch.tensor(dvec[0:fsd], dtype=torch.int64,
                                        device=x1.device)).item())
        M = int(torch.prod(torch.tensor(dvec[fsd:fed + 1], dtype=torch.int64,
                                        device=x1.device)).item())
        out = torch.empty((B,), dtype=torch.float32, device=x1.device)
        n = x1.numel()
        _cosine_flatten_kernel[(B,)](
            x1, x2, out, d0, d1, d2, d3, n, s0, s1, s2, s3,
            nd, d0, d1, d2, d3, M, B, NCHUNK=64)
        return out
