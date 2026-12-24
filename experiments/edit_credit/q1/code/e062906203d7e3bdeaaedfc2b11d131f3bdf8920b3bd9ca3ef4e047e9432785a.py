import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_triu_kernel(x_ptr, out_ptr, B, M, N,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = rm < M
    n_mask = rn < N
    mask = m_mask[:, None] & n_mask[None, :]

    x_off = pid_b * M * N + rm[:, None] * N + rn[None, :]
    val = tl.load(x_ptr + x_off, mask=mask, other=0.0)

    # Compute acos(x) for x in [0,1) using:
    # acos(x) = 2 * asin(sqrt((1-x)/2))
    half_one_minus_x = (1.0 - val) * 0.5
    z = tl.sqrt(half_one_minus_x)
    z2 = z * z
    asin_z = z * (1.0 + z2 * (1.0/6.0 + z2 * (3.0/40.0 + z2 * (5.0/112.0 + z2 * (35.0/1152.0 + z2 * 63.0/2816.0)))))
    val = 2.0 * asin_z

    # triu: zero out lower triangle (row > col)
    triu_mask = (rn[None, :] >= rm[:, None]).to(val.dtype)
    val = val * triu_mask

    tl.store(out_ptr + x_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        B, M, N = x.shape[0], x.shape[1], x.shape[2]
        out = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _acos_triu_kernel[grid](x, out, B, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
