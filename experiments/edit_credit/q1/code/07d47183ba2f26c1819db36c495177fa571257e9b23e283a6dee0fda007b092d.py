import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Y,
                           C,
                           L,
                           STRIDE, PAD, DIL,
                           BC,
                           KS: tl.constexpr):
    o = tl.program_id(0)

    out_len = tl.cdiv(L, STRIDE)

    for bc in tl.range(0, BC, 1):
        b = bc // C
        c = bc % C
        base = (b * C + c) * L

        start = o * STRIDE - PAD
        acc = tl.full((), float("-inf"), tl.float32)
        for k in tl.static_range(KS):
            idx = start + k * DIL
            mask = (idx >= 0) & (idx < L)
            x = tl.load(X + base + idx, mask=mask)
            x = tl.sqrt(x)
            acc = tl.maximum(acc, x)

        tl.store(Y + (bc * out_len + o), acc)


def _maxpool1d_out_len(L, kernel_size, stride, padding, dilation):
    return (L + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        KS = self.kernel_size
        STRIDE = self.stride
        PAD = self.padding
        DIL = self.dilation

        out_len = _maxpool1d_out_len(L, KS, STRIDE, PAD, DIL)
        y = torch.empty((B, C, out_len), device=x.device, dtype=x.dtype)

        BC = B * C
        grid = (out_len,)
        _sqrt_maxpool1d_kernel[grid](
            x, y,
            C,
            L,
            STRIDE, PAD, DIL,
            BC,
            KS=KS,
        )
        return y
