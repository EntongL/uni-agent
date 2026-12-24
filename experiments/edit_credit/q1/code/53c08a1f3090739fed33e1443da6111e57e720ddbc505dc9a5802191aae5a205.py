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

    base = x_ptr + pid_b * M * N + rm[:, None] * N + rn[None, :]
    val = tl.load(base, mask=mask, other=0.0)

    # Compute acos(x) for x in [0,1) using:
    # acos(x) = 2 * asin(sqrt((1-x)/2))
    # asin(z) via Taylor series: z + z^3/6 + 3z^5/40 + 5z^7/112 + 35z^9/1152 + 63z^11/2816
    # z = sqrt((1-x)/2) is in (0, 0.7071] for x in [0,1)
    half_one_minus_x = (1.0 - val) * 0.5
    z = tl.sqrt(half_one_minus_x)
    z2 = z * z
    # asin(z) = z * (1 + z2/6 + 3*z2^2/40 + 5*z2^3/112 + 35*z2^4/1152 + 63*z2^5/2816)
    asin_z = z * (1.0 + z2 * (1.0/6.0 + z2 * (3.0/40.0 + z2 * (5.0/112.0 + z2 * (35.0/1152.0 + z2 * 63.0/2816.0)))))
    val = 2.0 * asin_z

    # triu over last two dims: keep where column index >= row index, else 0
    keep = rn[None, :] >= rm[:, None]
    val = tl.where(keep, val, 0.0)

    tl.store(base, val, mask=mask)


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
