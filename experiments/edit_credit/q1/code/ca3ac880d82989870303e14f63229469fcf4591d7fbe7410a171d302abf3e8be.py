import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(X, Out,
                           K, S, D,
                           INB, OUTL,
                           CB: tl.constexpr, OB: tl.constexpr):
    c0 = tl.program_id(0) * CB
    j0 = tl.program_id(1) * OB
    c = c0 + tl.arange(0, CB)
    j = j0 + tl.arange(0, OB)

    cm = (c >= 0) & (c < INB)
    jm = (j >= 0) & (j < OUTL)

    base = D * (j * S - (K // 2))            # (OB,)

    v0 = tl.load(X + c[:, None] * INB + base[None, :],
                 mask=cm[:, None] & jm[None, :], other=float('-inf'))
    v1 = tl.load(X + c[:, None] * INB + (base + D)[None, :],
                 mask=cm[:, None] & jm[None, :], other=float('-inf'))
    v2 = tl.load(X + c[:, None] * INB + (base + 2 * D)[None, :],
                 mask=cm[:, None] & jm[None, :], other=float('-inf'))

    v0 = tl.sqrt(v0)
    v1 = tl.sqrt(v1)
    v2 = tl.sqrt(v2)

    m = tl.maximum(v0, v1)
    m = tl.maximum(m, v2)

    out_idx = tl.broadcast_to(c[:, None], (CB, OB)) * OUTL + \
        tl.broadcast_to(j[None, :], (CB, OB))
    out_mask = tl.broadcast_to(cm[:, None], (CB, OB)) & \
        tl.broadcast_to(jm[None, :], (CB, OB))
    tl.store(Out + out_idx, m, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.maxpool = nn.MaxPool1d(kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.K = kernel_size
        self.S = stride
        self.P = padding
        self.D = dilation

    def forward(self, x):
        B, C, L = x.shape
        x = x.contiguous()
        out_len = (L + 2 * self.P - self.D * (self.K - 1) - 1) // self.S + 1
        out = torch.empty((B, C, out_len), dtype=x.dtype, device=x.device)

        CB = triton.next_power_of_2(C)
        OB = triton.next_power_of_2(out_len)
        grid = (triton.cdiv(C, CB), triton.cdiv(out_len, OB))

        for b in range(B):
            _sqrt_maxpool1d_kernel[grid](
                x[b], out[b],
                self.K, self.S, self.D,
                L, out_len,
                CB, OB,
            )
        return out
