import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(x_ptr, t_ptr, M, N,
                      BM: tl.constexpr, BN: tl.constexpr):
    # t = transpose(x, 0, 1):  t[j, i] = x[i, j]   (scalar elementwise transpose)
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    offs_i = pid0 * BM + tl.arange(0, BM)
    offs_j = pid1 * BN + tl.arange(0, BN)
    for a in range(BM):
        i = pid0 * BM + a
        if i < M:
            base_in = i * N
            for b in range(BN):
                j = pid1 * BN + b
                if j < N:
                    v = tl.load(x_ptr + base_in + j)   # x[i, j]
                    tl.store(t_ptr + j * M + i, v)     # t[j, i]


@triton.jit
def _cumsum_kernel(t_ptr, out_ptr, M, N,
                   BM: tl.constexpr, BN: tl.constexpr):
    # out = cumsum(t, dim=1) inclusive along the contiguous last axis.
    #   out[r, j] = sum_{k=0..j} t[r, k]
    # Each program owns one output row r; a single sequential scan over the
    # contiguous axis with in-register running partials (no vector/tile ops).
    r = tl.program_id(0)
    offs_j = tl.arange(0, BN)
    row_base = r * N
    run = 0.0
    for b in range(BN):
        j = b
        if j < N:
            v = tl.load(t_ptr + row_base + j)          # t[r, j]
            run += v                                   # out[r, j] = sum_{k<=j} t[r, k]
            tl.store(out_ptr + row_base + j, run)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        dim1 = self.dim1
        dim2 = self.dim2
        ndim = x.dim()

        if ndim == 2 and dim1 == 0 and dim2 == 1:
            M, N = x.shape
            t = torch.empty_like(x)
            out = torch.empty_like(x)
            BM = min(triton.next_power_of_2(M), 32)
            BN = min(triton.next_power_of_2(N), 32)
            _transpose_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
                x, t, M, N, BM=BM, BN=BN)
            _cumsum_kernel[(M,)](t, out, M, N,
                                 BM=BM, BN=triton.next_power_of_2(N))
            return out
        else:
            out = torch.transpose(x, dim1, dim2)
            out = torch.cumsum(out, dim=dim2)
            return out
