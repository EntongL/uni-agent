import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_logsumexp_kernel(x1, x2, out,
                           M, N, K,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    b = tl.program_id(0)
    # Compute full product tile [BM, BN] = x1[b] @ x2[b], then logsumexp over M.
    m_off = tl.arange(0, BM)
    n_off = tl.arange(0, BN)
    m_mask = m_off < M
    n_mask = n_off < N

    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + tl.arange(0, BK)
        k_mask = k_off < K
        # x1 tile [BM, BK]
        x1_tile = tl.load(x1 + b * M * K + m_off[:, None] * K + k_off[None, :],
                          mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        # x2 tile [BK, BN]
        x2_tile = tl.load(x2 + b * K * N + k_off[:, None] * N + n_off[None, :],
                          mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc += tl.dot(x1_tile, x2_tile)

    # logsumexp over M (axis 0)
    row_max = tl.max(acc, axis=0)
    result = row_max + tl.log(tl.sum(tl.exp(acc - row_max[None, :]), axis=0))
    tl.store(out + b * N + n_off, result, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x1, x2):
        B, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((B, N), device=x1.device, dtype=torch.float32)
        BM = 16
        BN = 16
        BK = 16
        grid = (B,)
        _bmm_logsumexp_kernel[grid](x1, x2, out, M, N, K,
                                    BM=BM, BN=BN, BK=BK)
        return out
