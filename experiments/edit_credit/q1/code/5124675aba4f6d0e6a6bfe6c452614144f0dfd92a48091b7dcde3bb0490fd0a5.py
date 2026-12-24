import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _reduce_axis_kernel(X, Mean, Out, B, C, H, W, mean_dim, BLOCK: tl.constexpr):
    # reduce over a single axis of the 4-D tensor [B, C, H, W]
    pid = tl.program_id(0)
    if mean_dim == 0:
        # out[b] = mean over C*H*W
        b = pid
        numel = C * H * W
        base = b * numel
        offs = tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
        cnt = 0
        for i in range(0, numel, BLOCK):
            m = (i + offs) < numel
            acc += tl.load(X + base + i + offs, mask=m, other=0.0)
            cnt += tl.sum(m.to(acc.dtype))
        mean = tl.sum(acc) / cnt
        tl.store(Out + b, mean + tl.load(Mean))
    elif mean_dim == 1:
        # out[b, c] = mean over H*W
        b = pid // C
        c = pid % C
        numel = H * W
        base = (b * C + c) * numel
        offs = tl.arange(0, BLOCK)
        m = offs < numel
        x = tl.load(X + base + offs, mask=m, other=0.0)
        mean = tl.sum(x) / numel
        tl.store(Out + (b * C + c), mean + tl.load(Mean))
    elif mean_dim == 2:
        # out[b, c, w] = mean over H
        bc = pid // W
        w = pid % W
        b = bc // C
        c = bc % C
        offs = tl.arange(0, BLOCK)
        m = offs < H
        ptr = (b * C + c) * H * W + offs * W + w
        x = tl.load(X + ptr, mask=m, other=0.0)
        mean = tl.sum(x) / H
        tl.store(Out + (bc * W + w), mean + tl.load(Mean))
    else:
        # mean_dim == 3: out[b, c, h] = mean over W
        bh = pid // W
        h = pid % W
        b = bh // C
        c = bh % C
        base = (b * C + c) * H * W + h * W
        offs = tl.arange(0, BLOCK)
        m = offs < W
        x = tl.load(X + base + offs, mask=m, other=0.0)
        mean = tl.sum(x) / W
        tl.store(Out + (bh * W + h), mean + tl.load(Mean))


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        md = self.mean_dim
        if md == 0:
            out = torch.empty((B,), dtype=x.dtype, device=x.device)
            numel = C * H * W
            grid = (B,)
            block = max(16, triton.next_power_of_2(numel))
        elif md == 1:
            out = torch.empty((B, C), dtype=x.dtype, device=x.device)
            numel = H * W
            grid = (B * C,)
            block = max(16, triton.next_power_of_2(numel))
        elif md == 2:
            out = torch.empty((B, C, W), dtype=x.dtype, device=x.device)
            numel = H
            grid = (B * C * W,)
            block = max(16, triton.next_power_of_2(numel))
        else:
            out = torch.empty((B, C, H), dtype=x.dtype, device=x.device)
            numel = W
            grid = (B * C * H,)
            block = max(16, triton.next_power_of_2(numel))
        _reduce_axis_kernel[grid](x, self.mean, out, B, C, H, W, md, BLOCK=block)
        return out
