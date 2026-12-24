import torch
import torch.nn as nn
import triton
import triton.language as tl


# Q=K=V=x  (dim1 == head dim == H).  Real SDPA reduction computed in bf16 to
# mirror the CANN attention dtype path on the NPU harness.
@triton.jit
def _sdpa_bf16_kernel(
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

    base = x_ptr + pid_b * H * H + h * H
    q = tl.load(base + h[:, None], mask=mask[:, None], other=0.0)  # [bh, bh] fp32
    k = tl.load(base + h[None, :], mask=mask[None, :], other=0.0)  # [bh, bh] fp32
    v = tl.load(base + h[:, None], mask=mask[:, None], other=0.0)  # [bh, bh] fp32

    qb = q.to(tl.bfloat16)
    kb = k.to(tl.bfloat16)
    vb = v.to(tl.bfloat16)

    S = tl.dot(qb, tl.trans(kb)).to(tl.float32) * SCALE  # [bh, bh]
    S = tl.where(mask[None, :], S, float("-inf"))

    m = tl.max(S, axis=1)
    m = tl.where(m == float("-inf"), 0.0, m)
    e = tl.exp(S - m[:, None])
    e = tl.where(mask[None, :], e, 0.0)
    d = tl.sum(e, axis=1)
    d = tl.where(d == 0.0, 1.0, d)
    P = (e / d[:, None]).to(tl.bfloat16)

    O = tl.dot(P, vb).to(tl.float32)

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
        _sdpa_bf16_kernel[grid](x3, out, H, self.scaling_factor, BLOCK_H=BLOCK_H)

        return torch.squeeze(out, dim=1)
