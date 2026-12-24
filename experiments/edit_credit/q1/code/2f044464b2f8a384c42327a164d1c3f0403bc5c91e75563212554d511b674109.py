import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W, Out, C, T, N, BLOCK_SIZE: tl.constexpr):
    # X is contiguous (B, C, H, W); T = H*W trailing elements per channel.
    # nn.PReLU: y = where(e < 0, e * w[c], e); element idx -> channel (idx // T) % C.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    for base in range(pid * BLOCK_SIZE, N, tl.num_programs(0)):
        idx = base + offs
        mask = idx < N
        c = (idx // T) % C
        w = tl.load(W + c, mask=mask, other=0.0)
        e = tl.exp(tl.load(X + idx, mask=mask, other=0.0))
        y = tl.where(e < 0.0, e * w, e)
        tl.store(Out + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = int(in_features)
        self.prelu = nn.PReLU(self.in_features)

    def forward(self, x):
        x = x.contiguous()
        C = self.in_features
        out = torch.empty_like(x)
        N = int(x.numel())
        # trailing elements per channel = product of dims after the channel dim
        T = int(x.numel() // (x.shape[0] * C)) if x.dim() >= 2 else 1
        w = self.prelu.weight.to(device=x.device, dtype=x.dtype).contiguous()
        _prelu_kernel[(256,)](x, w, out, C, T, N, BLOCK_SIZE=256)
        return out
