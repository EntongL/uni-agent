import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_kernel(X, W, Out, C, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    for base in range(pid * BLOCK_SIZE, N, tl.num_programs(0)):
        idx = base + offs
        mask = idx < N
        c = idx % C
        w = tl.load(W + c, mask=mask, other=0.0)
        e = tl.exp(tl.load(X + idx, mask=mask, other=0.0))
        y = tl.where(w > 0.0, e * w, e * tl.maximum(w, 0.0))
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
        # Weight buffer lives on the same device/dtype as the input so the
        # Triton pointer argument is a GPU tensor, not a CPU tensor.
        w = self.prelu.weight.to(device=x.device, dtype=x.dtype).contiguous()
        _prelu_kernel[(256,)](x, w, out, C, N, BLOCK_SIZE=256)
        return out
