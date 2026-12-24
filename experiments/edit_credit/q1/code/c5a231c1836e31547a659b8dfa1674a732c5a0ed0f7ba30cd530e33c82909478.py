import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_partials_kernel(x1_ptr, x2_ptr, acc_ptr,
                                    K, eps,
                                    BM: tl.constexpr, BC: tl.constexpr):
    # Row r of the flattened inputs is a contiguous K-vector starting at
    # offset r * K (K == stride(0) of the contiguous batched tensor).
    # grid axis 1 (nchunks) splits that row into independent column chunks;
    # this program handles chunk pid1 of row r.  Each partial is reduced to
    # a scalar via a masked 1D tl.sum over the in-register tile, so the
    # tile size is bounded by the BC constexpr and never by M*K.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    offs = pid1 * BC + tl.arange(0, BC)
    m = offs < K
    a = tl.load(x1_ptr + pid0 * K + offs, mask=m, other=0.0)
    b = tl.load(x2_ptr + pid0 * K + offs, mask=m, other=0.0)
    dot = tl.sum(a * b)
    na = tl.sum(a * a)
    nb = tl.sum(b * b)
    nch = tl.num_programs(1)
    base = (pid0 * 3 + 0) * nch + pid1
    tl.store(acc_ptr + base, dot)
    tl.store(acc_ptr + base + nch, na)
    tl.store(acc_ptr + base + 2 * nch, nb)


@triton.jit
def _flatten_cosine_reduce_kernel(acc_ptr, out_ptr, eps,
                                  BC: tl.constexpr):
    # acc[r, c] = dot partial, acc[r, c + C] = ||a||^2 partial,
    # acc[r, c + 2C] = ||b||^2 partial,  with C = nchunks.
    # cosine_sim(r) = sum_c dot / ( sqrt(sum_c na) * sqrt(sum_c nb) + eps ).
    pid = tl.program_id(0)
    c = tl.arange(0, BC)
    nch = tl.num_programs(1)
    cm = c < nch
    base = (pid * 3 + 0) * nch + c
    dot = tl.sum(tl.load(acc_ptr + base, mask=cm, other=0.0))
    na = tl.sum(tl.load(acc_ptr + base + nch, mask=cm, other=0.0))
    nb = tl.sum(tl.load(acc_ptr + base + 2 * nch, mask=cm, other=0.0))
    sim = dot / (tl.sqrt(na) * tl.sqrt(nb) + eps)
    tl.store(out_ptr + pid, sim)


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim
        self.eps = 1e-8

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M = x1.shape[0]
        K = x1.stride(0)  # contiguous: K == prod(shape[1:]) == flatten size
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        BC = 8192
        nch = triton.cdiv(K, BC)
        BC_pad = triton.next_power_of_2(nch)
        acc = torch.empty((M, 3 * nch), dtype=x1.dtype, device=x1.device)
        _flatten_cosine_partials_kernel[(M, nch)](x1, x2, acc, K, self.eps,
                                                  BM=1, BC=BC)
        _flatten_cosine_reduce_kernel[(M, 1)](acc, out, self.eps, BC=BC_pad)
        return out
