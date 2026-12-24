import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _selfattn_kernel(X, O,
                     scale,
                     H,
                     BLOCK_H: tl.constexpr,
                     BLOCK_M: tl.constexpr):
    """Per (batch b, query i): softmax_j(scale * x[b,i,:] . x[b,j,:]) over j,
    then weighted sum over j of x[b,j,:]. X: [B, H, H], O: [B, H, H]."""
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    i = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m = tl.arange(0, BLOCK_M)

    # query rows: X[b, i, :]  -> [BLOCK_M, H]
    base = X + b * H * H
    qp = base + i[:, None] * H + m[None, :]
    q = tl.load(qp)  # [BLOCK_M, H]

    kcol = tl.arange(0, H)
    s_max = -float("inf")
    s_sum = 0.0
    acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)

    for j in range(0, H):
        # qk[b, i, j] = sum_m q[i, m] * x[b, j, m]
        kj = tl.load(base + j * H + m)  # [H]
        qk = tl.sum(q * kj[None, :], axis=1) * scale  # [BLOCK_M]
        s_max = tl.maximum(s_max, qk)
        p = tl.exp(qk - s_max)
        s_sum += p
        # acc[b, i, :] += p[i] * x[b, j, :]
        acc += p[:, None] * kj[None, :]

    out = acc / s_sum[:, None]  # [BLOCK_M, H]

    op = base + i[:, None] * H + m[None, :]
    tl.store(op, out.to(O.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        H = x.shape[1]
        out = torch.empty_like(x)

        BLOCK_M = 16
        grid = (H // BLOCK_M, B)
        _selfattn_kernel[grid](
            x, out,
            self.scaling_factor,
            H,
            BLOCK_H=H,
            BLOCK_M=BLOCK_M,
        )
        return out
