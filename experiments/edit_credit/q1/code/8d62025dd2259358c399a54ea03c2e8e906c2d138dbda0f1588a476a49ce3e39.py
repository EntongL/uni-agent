import torch
import triton
import triton.language as tl


@triton.jit
def _trans_cumsum_kernel(x_ptr, out_ptr,
                         M, N,
                         BM: tl.constexpr, BN: tl.constexpr):
    # 2-D contiguous x[M, N]. dim1=0, dim2=1.
    # Reference: t = transpose(x,0,1) -> t[j,i]=x[i,j]; out[j,i]=cumsum_j[t[j,:]] = sum_{k=0..i} x[k,j]
    # So out[j, i] = sum_{k=0..i} x[k, j].
    pid_m = tl.program_id(0)   # tiles over M (out rows j)
    pid_n = tl.program_id(1)   # tiles over N (out cols i)
    offs_j = pid_m * BM + tl.arange(0, BM)   # j
    offs_i = pid_n * BN + tl.arange(0, BN)   # i

    # Load a tile of out[j, i] = x[i, j].  Build a 2-D [BN, BM] tile:
    #   v[b, a] = x[ i=b , j=a ]
    off_in = offs_i[:, None] * N + offs_j[None, :]   # [BN, BM]
    mask_in = (offs_i[:, None] < N) & (offs_j[None, :] < M)
    v = tl.load(x_ptr + off_in, mask=mask_in, other=0.0)   # v[b, a] = x[i=b, j=a]

    # cumsum over i (the x-row index b, axis 0)
    acc = tl.cumsum(v, axis=0)   # acc[b, a] = sum_{k=0..b} x[k, j=a]

    # store out[j=a, i=b] at flat a*M + b  ->  off = offs_j[:, None] * M + offs_i[None, :]
    off_out = offs_j[:, None] * M + offs_i[None, :]   # [BM, BN]
    mask_out = (offs_j[:, None] < M) & (offs_i[None, :] < N)
    tl.store(out_ptr + off_out, tl.trans(acc), mask=mask_out)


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
        out = torch.empty_like(x)

        if ndim == 2 and dim1 == 0 and dim2 == 1:
            M, N = x.shape
            BM = min(triton.next_power_of_2(M), 128)
            BN = min(triton.next_power_of_2(N), 128)
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
            _trans_cumsum_kernel[grid](x, out, M, N,
                                       BM=BM, BN=BN)
        else:
            # generic fallback: permute + cumsum (kept on device, no CPU sync)
            out = torch.transpose(x, dim1, dim2)
            out = torch.cumsum(out, dim=dim2)
        return out
