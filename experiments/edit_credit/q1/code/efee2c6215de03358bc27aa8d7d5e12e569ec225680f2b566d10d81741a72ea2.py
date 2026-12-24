import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X,
    Y,
    N, C, L,
    OUT_L,
    stride_bn, stride_bc, stride_bl,
    stride_yn, stride_yc, stride_yl,
    K, S, PAD, D,
    OUT_BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    o = pid_o * OUT_BLOCK + tl.arange(0, OUT_BLOCK)
    o_mask = o < OUT_L

    base_x = X + pid_n * stride_bn + pid_c * stride_bc
    base_y = Y + pid_n * stride_yn + pid_c * stride_yc

    acc = tl.full((OUT_BLOCK,), float("-inf"), dtype=tl.float32)

    for k in range(0, K):
        k_val = k
        src = o * S - PAD + k_val * D
        valid = (src >= 0) & (src < L)
        m = o_mask & valid
        v = tl.load(base_x + src, mask=m, other=float("-inf"))
        v = tl.sqrt(v)
        acc = tl.maximum(acc, v)

    tl.store(base_y + o, acc, mask=o_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        K = self.kernel_size
        S = self.stride
        PAD = self.padding
        D = self.dilation
        OUT_L = (L + 2 * PAD - D * (K - 1) - 1) // S + 1

        y = torch.empty((N, C, OUT_L), dtype=x.dtype, device=x.device)

        OUT_BLOCK = 16
        grid = (N, C, triton.cdiv(OUT_L, OUT_BLOCK))
        _sqrt_maxpool1d_kernel[grid](
            x, y,
            N, C, L,
            OUT_L,
            x.stride(0), x.stride(1), x.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            K, S, PAD, D,
            OUT_BLOCK=OUT_BLOCK,
        )
        return y
