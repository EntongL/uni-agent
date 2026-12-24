import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(
    x1, x2, out,
    c, s,
    BLOCK: tl.constexpr,
):
    # x1,x2: (b, c, s) contiguous; out: (b, c)
    idx = tl.program_id(0)
    i0 = idx // c
    j = idx % c
    acc_dot = 0.0
    acc_x = 0.0
    acc_y = 0.0
    base = (i0 * c + j) * s
    for start in range(0, s, BLOCK):
        k = start + tl.arange(0, BLOCK)
        mask = k < s
        a = tl.load(x1 + base + k, mask=mask, other=0.0)
        b = tl.load(x2 + base + k, mask=mask, other=0.0)
        acc_dot += tl.sum(a * b)
        acc_x += tl.sum(a * a)
        acc_y += tl.sum(b * b)
    denom = tl.sqrt(acc_x) * tl.sqrt(acc_y)
    val = acc_dot / (denom + 1e-8)
    tl.store(out + idx, val)


class ModelNew(nn.Module):
    def __init__(self, padding_size, batch_size, sequence_length):
        super().__init__()
        self.pad = padding_size
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # F.pad on a 3D tensor uses only (left, right, top, bottom) on the
        # last two dims; the batch dim (dim0) is unchanged.
        left, right, top, bottom = self.pad
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        b = x1.shape[0]
        c = x1.shape[1] + top + bottom
        s = x1.shape[2] + left + right
        p1 = torch.zeros(b, c, s, device=x1.device, dtype=x1.dtype)
        p2 = torch.zeros(b, c, s, device=x1.device, dtype=x1.dtype)
        p1[:, top:top + x1.shape[1], left:left + x1.shape[2]] = x1
        p2[:, top:top + x1.shape[1], left:left + x1.shape[2]] = x2
        out = torch.empty(b * c, device=x1.device, dtype=x1.dtype)
        BLOCK = 128
        grid = (b * c,)
        _cosine_similarity_kernel[grid](
            p1, p2, out,
            c, s,
            BLOCK=BLOCK,
        )
        return out
