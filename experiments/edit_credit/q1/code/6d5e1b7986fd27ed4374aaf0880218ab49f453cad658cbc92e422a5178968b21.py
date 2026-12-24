import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(x_ptr, out_ptr, K, M, BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr):
    pid_k = tl.program_id(0)
    pid_m = tl.program_id(1)

    off_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = off_m < M
    off_k = tl.arange(0, BLOCK_K)
    k_mask = off_k < K

    base = (pid_k * K + off_k) * M + off_m[:, None]
    x = tl.load(x_ptr + base, mask=(m_mask[:, None] & k_mask[None, :]), other=float('-inf'))

    # tanh(x) = (e^x - e^-x) / (e^x + e^-x),  stable for both signs.
    t = tl.exp(x)
    r = 1.0 / t
    tanh_x = (t - r) / (t + r)

    # softmax over the K dim (axis 0) in float32
    mx = tl.max(tanh_x, 0)
    ex = tl.exp(tanh_x - mx)
    denom = tl.sum(ex, 0)
    sm = ex / denom

    tl.store(out_ptr + base, sm, mask=(m_mask[:, None] & k_mask[None, :]))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        K, C, H, W = x.shape
        M = C * H * W
        x2 = x.view(K, M)
        out = torch.empty_like(x2)
        BLOCK_K = min(triton.next_power_of_2(K), 128)
        BLOCK_M = 64
        grid = (K, triton.cdiv(M, BLOCK_M))
        _tanh_softmax_kernel[grid](x2, out, K, M, BLOCK_K, BLOCK_M)
        return out.view(K, C, H, W)
