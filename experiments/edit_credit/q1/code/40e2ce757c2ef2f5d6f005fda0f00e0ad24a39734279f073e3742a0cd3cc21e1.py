import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linear_glu_ne_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # N = out_features * 2 (full linear output width)
    # out width = N // 2
    # Each program computes BLOCK_N columns of the output (N//2 wide),
    # which requires 2*BLOCK_N columns of the linear (x-half and gate-half).
    pid = tl.program_id(0)
    num_n = tl.cdiv(N // 2, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < (N // 2)

    # x-half columns: [0, N//2)
    x_col = offs_n
    # gate-half columns: [N//2, N)
    g_col = N // 2 + offs_n

    x_ptrs = x_ptr + (offs_m[:, None] * K) + offs_k[None, :]
    wx_ptrs = w_ptr + (x_col[None, :] * K) + offs_k[:, None]
    wg_ptrs = w_ptr + (g_col[None, :] * K) + offs_k[:, None]

    acc_x = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        xv = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        wx = tl.load(wx_ptrs, mask=n_mask[None, :], other=0.0)
        wg = tl.load(wg_ptrs, mask=n_mask[None, :], other=0.0)
        acc_x += tl.dot(xv, wx)
        acc_g += tl.dot(xv, wg)
        x_ptrs += BLOCK_K
        wx_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K

    bx = tl.load(b_ptr + x_col, mask=n_mask, other=0.0)
    bg = tl.load(b_ptr + g_col, mask=n_mask, other=0.0)
    acc_x += bx[None, :]
    acc_g += bg[None, :]

    sig = tl.sigmoid(acc_g)
    result = acc_x * sig
    out = (result != 0).to(tl.int8)

    out_ptrs = out_ptr + (offs_m[:, None] * (N // 2)) + offs_n[None, :]
    tl.store(out_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features * 2)
        self.glu = nn.GLU()

    def forward(self, x):
        w = self.linear.weight
        b = self.linear.bias
        M = x.shape[0]
        N = self.out_features * 2
        K = self.in_features

        out = torch.empty((M, self.out_features), device=x.device, dtype=torch.int8)

        BLOCK_M = 16
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(self.out_features, BLOCK_N),)
        _linear_glu_ne_kernel[grid](
            x, w, b, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )

        return out
