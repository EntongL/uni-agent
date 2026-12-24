import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(T, O, THRESHOLD,
                     M, P, Q, R,
                     BLOCK_M: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_Q: tl.constexpr):
    pid = tl.program_id(0)

    # rot90 k=1 over dims (1,2): out[n, i, j, k] = in[n, P-1-j, i, k]
    # Inverse: read in[n, m, i, k] into out[n, i, j, k] with m = P-1-j.
    offs_m = tl.arange(0, BLOCK_M)
    offs_p = tl.arange(0, BLOCK_P)
    offs_q = tl.arange(0, BLOCK_Q)

    n = pid * BLOCK_M + offs_m          # n = m
    i = offs_p
    j = (P - 1) - n
    k = offs_q

    in_off = ((n[:, None, None] * P + i[None, :, None]) * Q + j[None, None, :]) * R + k[None, None, :]
    out_off = ((n[:, None, None] * P + i[None, :, None]) * Q + offs_q[None, None, :])

    in_mask = ((n[:, None, None] < M) & (i[None, :, None] < P) & (j[None, None, :] < Q))
    out_mask = ((n[:, None, None] < M) & (i[None, :, None] < P) & (offs_q[None, None, :] < Q))

    vals = tl.load(T + in_off, mask=in_mask, other=0.0)
    res = vals > THRESHOLD
    tl.store(O + out_off, res, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        tensor = self.tensor
        shape = tensor.shape
        M, P, Q, R = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty_like(tensor)

        BLOCK_M = 16
        BLOCK_P = 16
        BLOCK_Q = 16
        grid = (triton.cdiv(M, BLOCK_M),)
        _gt_rot90_kernel[grid](
            tensor, out, threshold,
            M, P, Q, R,
            BLOCK_M=BLOCK_M, BLOCK_P=BLOCK_P, BLOCK_Q=BLOCK_Q,
        )
        return out
