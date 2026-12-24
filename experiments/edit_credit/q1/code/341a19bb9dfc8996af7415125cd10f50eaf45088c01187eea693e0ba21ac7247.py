import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(x_ptr, w_ptr, out_ptr, N, C, T, TILE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    for s in tl.range(pid, T, npg):
        idx = s * TILE + tl.arange(0, TILE)
        m = idx < N
        x = tl.load(x_ptr + idx, mask=m, other=0.0)
        e = tl.exp(x)
        ch = (idx % C)
        w = tl.load(w_ptr + ch, mask=m, other=0.0)
        res = tl.where(e > 0.0, e, e * w)
        tl.store(out_ptr + idx, res, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)

    def forward(self, x):
        w = self.prelu.weight
        out = torch.empty_like(x)
        N = x.numel()
        C = w.shape[0]
        T = (N + 255) // 256
        _exp_prelu_kernel[(256,)](x, w, out, N, C, T, 256)
        return out
