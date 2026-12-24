import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(x_ptr, index_ptr, out_ptr,
                             M, N, K,
                             BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    m_mask = offs_m < M
    n_mask = offs_n < N

    idx = tl.load(index_ptr + offs_n, mask=n_mask, other=0)

    # x layout: [M, 2*N], GLU dim=1 -> x1 = x[:, :N], x2 = x[:, N:]
    # x1[m, idx] = x_ptr[m, idx], x2[m, idx] = x_ptr[m, idx + N]
    offs_m2 = offs_m[:, None]
    idx_b = idx[None, :]
    mask = m_mask[:, None] & n_mask[None, :]

    x1 = tl.load(x_ptr + offs_m2 * (2 * N) + idx_b, mask=mask, other=0.0)
    x2 = tl.load(x_ptr + offs_m2 * (2 * N) + idx_b + N, mask=mask, other=0.0)

    out = x1 * tl.sigmoid(x2)

    out_off = offs_m2 * K + idx_b
    tl.store(out_ptr + out_off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        M, C = x.shape
        N = C // 2
        K = self.index.shape[0]
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)
        index = self.index

        BM = 32
        BN = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _glu_index_select_kernel[grid](
            x, index, out, M, N, K,
            BM=BM, BN=BN,
        )
        return out
