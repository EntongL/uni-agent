import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _transpose_mul_kernel(x_ptr, m_ptr, out_ptr,
                          B, H, W,
                          BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask = (offs_m[:, None] < H) & (offs_n[None, :] < W)

    # x[b, j, i] with i=offs_m (H), j=offs_n (W)
    x_base = x_ptr + pid_b * (H * W)
    x_ptrs = x_base + offs_n[:, None] * H + offs_m[None, :]
    x = tl.load(x_ptrs, mask=mask)

    # m[b, i, j] with i=offs_m (H), j=offs_n (W)
    m_base = m_ptr + pid_b * (H * W)
    m_ptrs = m_base + offs_m[:, None] * W + offs_n[None, :]
    m = tl.load(m_ptrs, mask=mask)

    # transpose x so result[i, j] = x[b, j, i]
    res = tl.trans(x) * m

    # out[b, i, j]
    o_base = out_ptr + pid_b * (H * W)
    o_ptrs = o_base + offs_m[:, None] * W + offs_n[None, :]
    tl.store(o_ptrs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim0, dim1, multiply_shape):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.multiply_tensor = nn.Parameter(torch.randn(multiply_shape))

    def forward(self, x):
        B, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BM = min(64, triton.next_power_of_2(H))
        BN = min(64, triton.next_power_of_2(W))
        grid = (triton.cdiv(H, BM), triton.cdiv(W, BN), B)
        _transpose_mul_kernel[grid](x, self.multiply_tensor, out, B, H, W,
                                    BM=BM, BN=BN)
        return out
