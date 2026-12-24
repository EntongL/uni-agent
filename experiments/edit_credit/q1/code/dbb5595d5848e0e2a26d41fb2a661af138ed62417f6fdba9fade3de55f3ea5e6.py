import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_logsumexp_kernel(x1, x2, out,
                           M, N, K,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one (batch, n) tile.
    # Layout: grid = (B * N)
    n = pid % N
    b = pid // N

    # x1: [B, M, K], x2: [B, K, N]
    # result[b, n] = logsumexp over m of (x1[b] @ x2[b])[:, n]

    # Load x2 column n: [K]
    k_off = tl.arange(0, BK)
    x2_col = tl.load(x2 + b * K * N + k_off * N + n)  # [BK]

    # Accumulate over m in tiles of BM
    acc = tl.zeros([BM], dtype=tl.float32)
    for m0 in range(0, M, BM):
        m_off = m0 + tl.arange(0, BM)
        m_mask = m_off < M
        # x1 tile: [BM, BK]
        x1_tile = tl.load(x1 + b * M * K + m_off[:, None] * K + k_off[None, :],
                          mask=m_mask[:, None], other=0.0)
        # dot: [BM]
        prod = tl.sum(x1_tile * x2_col[None, :], axis=1)  # [BM]
        acc += prod

    # logsumexp over m
    m_max = tl.max(acc)
    result = m_max + tl.log(tl.sum(tl.exp(acc - m_max)))
    tl.store(out + b * N + n, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size

    def forward(self, x1, x2):
        B, M, K = x1.shape
        N = x2.shape[2]
        out = torch.empty((B, N), device=x1.device, dtype=torch.float32)
        BM = 16
        BN = 1
        BK = K
        grid = (B * N,)
        _bmm_logsumexp_kernel[grid](x1, x2, out, M, N, K,
                                    BM=BM, BN=BN, BK=BK)
        return out
