import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_isin_kernel(
    x_ptr, values_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = pid * BM
    offs_m = row_start + tl.arange(0, BM)
    m_mask = offs_m < M

    offs_n = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k0 in range(0, K, BK):
        koff = k0 + offs_k
        kmask = koff < K
        xv = tl.load(x_ptr + offs_m, mask=m_mask, other=0)
        vv = tl.load(values_ptr + koff, mask=kmask, other=0)
        # (BM, BK) == (BK,) broadcast: 1 where xv matches value
        match = (xv[:, None] == vv[None, :]).to(tl.int32)
        acc += tl.sum(match, axis=1)[:, None]

    isin = (acc > 0) & m_mask[:, None]
    optr = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(optr, isin, mask=m_mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        M = x.shape[0]
        N = y.shape[0]
        K = values.shape[0]
        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM),)
        _meshgrid_isin_kernel[grid](
            x, values, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out
