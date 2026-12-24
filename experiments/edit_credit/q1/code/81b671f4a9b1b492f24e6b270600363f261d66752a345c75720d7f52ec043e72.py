import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_index_select_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    M,
    K,
    H,
    I,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)

    m_mask = rm < M
    n_mask = rn < I

    col = tl.load(idx_ptr + rn, mask=n_mask, other=0)
    col_mask = n_mask

    x_off = rm[:, None] * K + col[None, :]
    mask = m_mask[:, None] & col_mask[None, :]

    a = tl.load(x_ptr + x_off, mask=mask, other=0.0)
    b = tl.load(x_ptr + x_off + H, mask=mask, other=0.0)

    out = a * tl.sigmoid(b)

    out_off = rm[:, None] * I + col[None, :]
    tl.store(out_ptr + out_off, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim, index_size):
        super().__init__()
        self.input_size = input_size
        self.dim = dim
        self.index_size = index_size
        self.index = nn.Parameter(
            torch.tensor(range(index_size), dtype=torch.int32), requires_grad=False
        )

    def forward(self, x):
        M, K = x.shape
        H = K // 2
        I = self.index_size
        out = torch.empty((M, I), device=x.device, dtype=x.dtype)

        BM = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(I, BN))
        _glu_index_select_kernel[grid](
            x,
            self.index,
            out,
            M,
            K,
            H,
            I,
            BM=BM,
            BN=BN,
        )
        return out
