import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(
    IN, OUT,
    C, H, W, KH, KW,
    H_out, W_out,
    K,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    pos = tl.program_id(2)
    oh = pos // W_out
    ow = pos % W_out

    kh = tl.arange(0, BLOCK_K)
    kw = tl.arange(0, BLOCK_K)
    mask2d = (kh[:, None] < KH) & (kw[None, :] < KW)

    base_h = oh + kh - 1
    base_w = ow + kw - 1
    val = tl.load(IN + b * C * H * W + c * H * W + base_h[:, None] * W + base_w[None, :],
                  mask=mask2d, other=0.0)

    # column within output = c*K + kh*KH + kw
    col = c * K + kh[:, None] * KH + kw[None, :]
    tl.store(OUT + b * (H_out * W_out) * K + pos * K + col, val, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        x = torch.arange(start, end, step)  # matches reference (result discarded)
        inp = input_tensor.contiguous()
        B, C, H, W = inp.shape
        K = self.kernel_size
        s = self.stride
        p = self.padding
        H_out = (H + 2 * p - K) // s + 1
        W_out = (W + 2 * p - K) // s + 1
        Kk = K * K
        out = torch.empty((B, H_out * W_out, C * Kk), dtype=inp.dtype, device=inp.device)

        BLOCK_K = max(8, triton.next_power_of_2(K))
        grid = (B, C, H_out * W_out)
        _unfold_kernel[grid](
            inp, out, C, H, W, K, K, H_out, W_out, K, BLOCK_K=BLOCK_K
        )
        return out
