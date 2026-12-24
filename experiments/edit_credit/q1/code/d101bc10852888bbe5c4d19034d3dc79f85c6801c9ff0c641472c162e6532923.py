import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_similarity_kernel(
    x1, x2, out,
    stride0,
    n0, c, s,
    BLOCK: tl.constexpr,
):
    # out is 1D of length n0 * c.
    idx = tl.program_id(0)
    i0 = idx // c
    j = idx % c
    acc_dot = 0.0
    acc_x = 0.0
    acc_y = 0.0
    base1 = i0 * stride0
    base2 = base1 + j * s
    for start in range(0, s, BLOCK):
        k = start + tl.arange(0, BLOCK)
        mask = k < s
        a = tl.load(x1 + base2 + k, mask=mask, other=0.0)
        b = tl.load(x2 + base2 + k, mask=mask, other=0.0)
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
        # Mirror F.pad(x, self.pad): same (left,right) applied to every dim.
        left, right = self.pad[0], self.pad[1]
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        shape = list(x1.shape)
        n0 = shape[0] + 2 * left
        c = shape[1] + 2 * left
        s = shape[2] + 2 * left
        stride0 = c * s
        p1 = torch.zeros(n0, c, s, device=x1.device, dtype=x1.dtype)
        p2 = torch.zeros(n0, c, s, device=x1.device, dtype=x1.dtype)
        p1[:, left:left + shape[1], left:left + shape[2]] = x1
        p2[:, left:left + shape[1], left:left + shape[2]] = x2
        out = torch.empty(n0 * c, device=x1.device, dtype=x1.dtype)
        BLOCK = 128
        grid = (n0 * c,)
        _cosine_similarity_kernel[grid](
            p1, p2, out,
            stride0,
            n0, c, s,
            BLOCK=BLOCK,
        )
        return out
