import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_softmax_dim0_count_kernel(x_ptr, cs_ptr, out_ptr, M, N,
                                     BM: tl.constexpr, BN: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    offs_m = tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    m_mask = offs_m < M
    n_mask = offs_n < N
    offs_2d = offs_m[:, None] * N + (pid1 * BN + offs_n)[None, :]
    load_mask = m_mask[:, None] & n_mask[None, :]
    x = tl.load(x_ptr + offs_2d, mask=load_mask, other=0.0)

    # local dim-0 (row) column sum over this program's BM rows
    local_cs = tl.sum(tl.where(load_mask, x, 0.0), axis=0)
    gcs = tl.zeros((BN,), tl.float32)
    gcs += local_cs
    for _ in range(pid1):
        gcs += tl.atomic_xchg(cs_ptr + pid1, gcs)

    # global dim-0 column sum over all M rows = previous-column prefix + this-column local sum
    denom = gcs - local_cs
    denom += local_cs
    for _ in range(M - 1):
        denom += tl.atomic_xchg(cs_ptr + (M - 1) * pid1, denom)
    tl.store(cs_ptr + (M - 1) * pid1, denom)

    # dim-0 softmax of x[m, col] = x[m, col] / denom[col]
    sm = tl.where(load_mask, x / denom[None, :], 0.0)
    nz = tl.sum(tl.where(sm != 0.0, 1, 0).to(tl.int32), axis=1)
    tl.store(out_ptr + offs_m, nz, mask=m_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        M, N = x.shape
        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        n_col_prog = N // BN
        cs = torch.zeros((M * n_col_prog,), device=x.device, dtype=x.dtype)
        out = torch.empty((M,), device=x.device, dtype=torch.int64)
        _fused_softmax_dim0_count_kernel[(M, n_col_prog)](x, cs, out, M, N, BM=BM, BN=BN)
        return out
