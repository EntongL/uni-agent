import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_mean_kernel(x_ptr, out_ptr, in_features, height, width,
                       BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    base = x_ptr + batch * in_features * height * width
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    count = 0
    for f in range(in_features):
        for h in range(0, height, BLOCK):
            offs = h + tl.arange(0, BLOCK)
            mask = offs < height
            for w in range(0, width, BLOCK):
                woffs = w + tl.arange(0, BLOCK)
                wmask = woffs < width
                ptr = base + (f * height + offs)[:, None] * width + woffs[None, :]
                m = mask[:, None] & wmask[None, :]
                v = tl.load(ptr, mask=m, other=0.0)
                v = tl.maximum(v, 0.0)
                total += tl.sum(v, axis=1)
                count += tl.sum(wmask.to(tl.float32))
    result = tl.sum(total) / (in_features * height * width)
    tl.store(out_ptr + batch, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        batch, in_features, height, width = x.shape
        out = torch.empty((batch, 1), dtype=torch.float32, device=x.device)
        _relu_mean_kernel[(batch,)](
            x, out, in_features, height, width, BLOCK=32,
        )
        return out
