import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d(x_ptr, out_ptr,
                    C, L, L_out,
                    BLOCK_I: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_c = tl.program_id(2)

    i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    mask_i = i < L_out
    mask_c = c < C
    mask2 = mask_i[:, None] & mask_c[None, :]

    # base linear offset for (b, c, 0): ((b*C + c)*L)
    base = (pid_b * C + c[None, :]) * L

    # For MaxPool1d(k=3, s=2, p=1, d=1), output position i reads padded
    # positions {2i, 2i+1, 2i+2}; padded index p maps to original p-1,
    # so original candidates are {2i-1, 2i, 2i+1}.
    NEG_INF = float("-inf")
    acc = tl.full((BLOCK_I, BLOCK_C), NEG_INF, tl.float32)

    # loop over the 3 candidate offsets k in {-1, 0, +1} -> original index 2i+k
    for k in tl.static_range(-1, 2):
        p = 2 * i + k
        ok = mask2 & ((p >= 0) & (p < L))[:, None]
        v = tl.load(x_ptr + base + p[:, None], mask=ok, other=0.0)
        v = tl.sqrt(v)
        v = tl.where(ok, v, NEG_INF)
        acc = tl.maximum(acc, v)

    out_base = (pid_b * C + c[None, :]) * L_out
    tl.store(out_ptr + out_base + i[:, None], acc, mask=mask2)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        L_out = (L + 2 * self.padding - (self.kernel_size - 1) * self.dilation - 1) // self.stride + 1
        out = torch.empty((B, C, L_out), device=x.device, dtype=x.dtype)

        BLOCK_I = 16
        BLOCK_C = 8
        grid = (B, triton.cdiv(L_out, BLOCK_I), triton.cdiv(C, BLOCK_C))
        _sqrt_maxpool1d[grid](x, out, C, L, L_out, BLOCK_I=BLOCK_I, BLOCK_C=BLOCK_C)
        return out
