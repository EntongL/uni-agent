import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv2d_tanh_relu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C, H, W, OH, OW, K, OF,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n_blocks = OF // BLOCK_N
    m_total = N * OH * OW
    m_idx = pid // num_n_blocks
    n_idx = pid % num_n_blocks

    m_off = m_idx * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_off < m_total
    m_n = m_off // (OH * OW)
    m_hw = m_off % (OH * OW)
    m_oh = m_hw // OW
    m_ow = m_hw % OW

    n_off = n_idx * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for c in range(0, C):
        for kh in range(0, K):
            for kw in range(0, K):
                ih = m_oh + kh
                iw = m_ow + kw
                a_mask = m_mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                # Load as float16 to match NPU, then multiply in float32
                a = tl.load(x_ptr + m_n * (C * H * W)
                            + c * (H * W)
                            + ih * W + iw,
                            mask=a_mask, other=0.0).to(tl.float16)
                b = tl.load(w_ptr + n_off * (C * K * K)
                            + c * (K * K) + kh * K + kw).to(tl.float16)
                # Multiply in float32 (like hardware: fp16 inputs, fp32 accumulate)
                acc += (a.to(tl.float32)[:, None] * b.to(tl.float32)[None, :])

    bias = tl.load(b_ptr + n_off)
    acc += bias[None, :]

    result = tl.math.tanh(acc)
    result = tl.maximum(result, 0.0)

    tl.store(out_ptr + m_n * (OF * OH * OW)
             + n_off[None, :] * (OH * OW)
             + m_oh[:, None] * OW + m_ow[:, None],
             result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_channels, kernel_size, num_filters):
        super().__init__()
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.num_filters = num_filters
        self.conv = nn.Conv2d(input_channels, num_filters, kernel_size)

    def forward(self, x):
        weight = self.conv.weight
        bias = self.conv.bias
        N, C, H, W = x.shape
        K = self.kernel_size
        OF = self.num_filters
        OH = H - K + 1
        OW = W - K + 1

        out = torch.empty((N, OF, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK_M = 32
        BLOCK_N = 32
        m_total = N * OH * OW
        grid = ((m_total + BLOCK_M - 1) // BLOCK_M * (OF // BLOCK_N),)
        _conv2d_tanh_relu_kernel[grid](
            x, weight, bias, out,
            N, C, H, W, OH, OW, K, OF,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
        return out
