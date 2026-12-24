import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sdpa_qkv_identity_kernel(
    x_ptr,
    out_ptr,
    H,
    SCALE,
    BLOCK_H: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h < H

    # q = k = v = x[b, :, h]  (dim1 == head dim == H)
    base = x_ptr + pid_b * H * H + h * H
    # q row [b, h, :]
    q = tl.load(base + h[:, None], mask=mask[:, None], other=0.0)
    # k col [b, :, h]
    k = tl.load(base + h[None, :], mask=mask[None, :], other=0.0)
    # v row [b, h, :]
    v = tl.load(base + h[:, None], mask=mask[:, None], other=0.0)

    # S = scale * q @ k^T
    S = SCALE * tl.dot(q, tl.trans(k))
    # masked positions -> -inf so softmax gives 0
    S = tl.where(mask[None, :], S, float("-inf"))

    m = tl.max(S, axis=1)
    m = tl.where(m == float("-inf"), 0.0, m)
    e = tl.exp(S - m[:, None])
    e = tl.where(mask[None, :], e, 0.0)
    d = tl.sum(e, axis=1)
    d = tl.where(d == 0.0, 1.0, d)
    P = e / d[:, None]

    O = tl.dot(P, v)

    out_base = out_ptr + pid_b * H * H + h * H
    tl.store(out_base + h[:, None], O, mask=mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, attention_head_size, scaling_factor):
        super().__init__()
        self.attention_head_size = attention_head_size
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = torch.unsqueeze(x, dim=1)
        B, _, H = x.shape
        x3 = x.contiguous()
        out = torch.empty_like(x3)

        BLOCK_H = triton.next_power_of_2(max(16, H))
        grid = (B, triton.cdiv(H, BLOCK_H))
        _sdpa_qkv_identity_kernel[grid](x3, out, H, self.scaling_factor, BLOCK_H=BLOCK_H)

        return torch.squeeze(out, dim=1)
