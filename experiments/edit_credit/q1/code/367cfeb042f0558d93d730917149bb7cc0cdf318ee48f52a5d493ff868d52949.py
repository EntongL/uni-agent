import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(X, T, OUT, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    t = tl.load(T + offs, mask=mask, other=0.0)
    # F.l1_loss(-x, target, 'mean') == mean(|(-x) - t|) == mean(|x + t|)
    s = tl.sum(tl.abs(x + t), 0)
    res = s * (1.0 / N)
    tl.store(OUT, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, target_size):
        super().__init__()
        self.input_size = input_size
        self.target_size = target_size

    def forward(self, x, target):
        dev = x.device
        x = x.contiguous()
        target = target.contiguous()
        N = x.numel()
        out = torch.empty((), device=dev, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _neg_l1_kernel[(1,)](x, target, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


if __name__ == "__main__":
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    ref = F.l1_loss(-x, target)
    cand = ModelNew(128, 128)(x, target)
    print("ref", ref.item())
    print("cand", cand.item())
    print("close", torch.allclose(ref, cand))
