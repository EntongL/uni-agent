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
    BLOCK_K: tl.constexpr,
):
    # im2col + tl.dot approach
    # A: (BLOCK_M, BLOCK_K) - im2col patches
    # B: (BLOCK_K, BLOCK_N) - weight
    # C: (BLOCK_M, BLOCK_N) - output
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

    # K_dim = C * K * K = 144, pad to BLOCK_K=256
    for k_start in range(0, C * K * K, BLOCK_K):
        k_off = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_off < C * K * K
        # k_off maps to (c, kh, kw): c = k_off // (K*K), rem = k_off % (K*K), kh = rem // K, kw = rem % K
        kc = k_off // (K * K)
        k_rem = k_off % (K * K)
        kh = k_rem // K
        kw = k_rem % K

        # Load A: (BLOCK_M, BLOCK_K)
        ih = m_oh[:, None] + kh[None, :]
        iw = m_ow[:, None] + kw[None, :]
        a_mask = m_mask[:, None] & k_mask[None, :] & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        a = tl.load(x_ptr + m_n[:, None] * (C * H * W)
                    + kc[None, :] * (H * W)
                    + ih * W + iw,
                    mask=a_mask, other=0.0)

        # Load B: (BLOCK_K, BLOCK_N)
        b = tl.load(w_ptr + n_off[None, :] * (C * K * K)
                    + k_off[:, None],
                    mask=k_mask[:, None], other=0.0)

        acc = tl.dot(a, b, acc)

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
        BLOCK_K = 256
        m_total = N * OH * OW
        grid = ((m_total + BLOCK_M - 1) // BLOCK_M * (OF // BLOCK_N),)
        _conv2d_tanh_relu_kernel[grid](
            x, weight, bias, out,
            N, C, H, W, OH, OW, K, OF,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
        )
        return out
