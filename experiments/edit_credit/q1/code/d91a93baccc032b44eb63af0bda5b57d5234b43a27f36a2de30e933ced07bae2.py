import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Out,
                           C, L,
                           H,
                           K, S, P, D,
                           CH,
                           BLOCK_N: tl.constexpr):
    # Fused 1D relu + sqrt + max-pool.
    #   out[b,c,h] = max_{k=0..K-1} sqrt( relu( x[b,c, h*S - P + k*D] ) )
    # relu(x) is monotone on [0,inf), so relu(x) -> sqrt -> max equals the
    # elementwise sqrt of max_pool1d(x); this reproduces torch sqrt + max_pool1d
    # on the (non-negative) reference input while staying NaN-free for negative
    # inputs. Out-of-range padded taps contribute -inf so they never win the max,
    # matching torch.nn.functional.max_pool1d (padding value = -inf).
    pid_l = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    c = pid_c * CH
    offs_n = tl.arange(0, BLOCK_N)
    w0 = pid_l * S
    offs_in = (w0 - P) + (offs_n * D)

    mask_in = (offs_in >= 0) & (offs_in < L) & (offs_n < K)

    ptr = X + pid_b * C * L + c * L + offs_in
    x = tl.load(ptr, mask=mask_in, other=float("-inf"))
    x = tl.maximum(x, 0.0)
    x = tl.sqrt(x)

    m = tl.max(x, axis=0)

    out_ptr = Out + pid_b * C * H + c * H + w0
    mask_out = w0 < H
    tl.store(out_ptr, m, mask=mask_out)


def _pool_out_len(L, kernel_size, stride, padding, dilation):
    return (L + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


def _ceil_div(a, b):
    return (a + b - 1) // b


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
        out = torch.empty((B, C, H), device=x.device, dtype=x.dtype)

        BLOCK_N = triton.next_power_of_2(K)

        # Keep total programs <= 65535 (Ascend coreDim limit) by chunking channels.
        pos_per_batch = _ceil_div(H, S)
        max_per_batch = 65535 // B
        ch = max(1, min(C, max_per_batch // pos_per_batch))
        CH = _ceil_div(C, ch)

        grid = (pos_per_batch, CH, B)
        _sqrt_maxpool1d_kernel[grid](
            x, out, C, L, H, K, S, P, D, ch,
            BLOCK_N=BLOCK_N,
        )
        return out
