import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Out,
                           C, L,
                           H, W,
                           K, S, P, D,
                           BLOCK_L: tl.constexpr,
                           BLOCK_K: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_l = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_k = tl.arange(0, BLOCK_K)
    offs_w = tl.arange(0, BLOCK_L)
    w0 = pid_l * S

    # input window for this output position
    win_start = w0 - P
    offs_in = win_start + (offs_k[None, :] * D + offs_w[:, None])

    mask_in = (offs_in >= 0) & (offs_in < L)

    ptr = X + pid_b * C * L + pid_c * L + offs_in
    neg_inf = tl.full([BLOCK_L, BLOCK_K], float("-inf"), dtype=X.dtype.element_ty)
    x = tl.load(ptr, mask=mask_in, other=neg_inf)
    x = tl.sqrt(x)

    m = tl.max(x, axis=1)

    out_ptr = Out + pid_b * C * H + pid_c * H + w0
    mask_out = w0 < H
    tl.store(out_ptr, m, mask=mask_out)


def _pool_out_len(L, kernel_size, stride, padding, dilation):
    return (L + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.dilation = int(dilation)

    def forward(self, x):
        K = self.kernel_size
        S = self.stride
        P = self.padding
        D = self.dilation

        x = x.contiguous()
        B, C, L = x.shape
        H = _pool_out_len(L, K, S, P, D)
        W = K
        out = torch.empty((B, C, H), device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_L = triton.next_power_of_2(W)

        grid = (C, triton.cdiv(H, S), B)
        _sqrt_maxpool1d_kernel[grid](
            x, out, C, L, H, W, K, S, P, D,
            BLOCK_L=BLOCK_L, BLOCK_K=BLOCK_K,
        )
        return out
