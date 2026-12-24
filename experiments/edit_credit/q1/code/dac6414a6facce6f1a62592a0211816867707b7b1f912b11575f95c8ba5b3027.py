import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(Xp, Idx, Op, M, N, C, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    idx = tl.load(Idx + rn)

    m_mask = rm < M
    n_mask = rn < C

    half = N // 2
    x1_ptr = Xp + rm[:, None] * N + rn[None, :]
    x2_ptr = Xp + rm[:, None] * N + half + rn[None, :]
    full_mask = m_mask[:, None] & n_mask[None, :]

    x1 = tl.load(x1_ptr, mask=full_mask, other=0.0)
    x2 = tl.load(x2_ptr, mask=full_mask, other=0.0)

    s = tl.sigmoid(x2)
    out = x1 * s

    out_ptr = Op + rm[:, None] * C + idx[None, :]
    tl.store(out_ptr, out, mask=full_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.glu = nn.GLU(dim=dim)
        self.index = nn.Parameter(torch.tensor(range(index_size)), requires_grad=False)

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        C = self.index_size
        out = torch.empty((M, C), device=x.device, dtype=x.dtype)

        x = x.contiguous()

        BM = 16
        BN = 16
        grid = (triton.cdiv(M, BM), triton.cdiv(C, BN))
        _glu_index_select_kernel[grid](x, self.index, out, M, N, C, BM, BN)
        return out
