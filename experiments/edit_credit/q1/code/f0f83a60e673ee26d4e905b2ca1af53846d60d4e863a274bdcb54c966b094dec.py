import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _neg_l1_kernel(X, T, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    t = tl.load(T + offs, mask=mask)
    # F.l1_loss(-x, target, 'mean') == mean(|(-x) - t|) == mean(|x + t|)
    acc = tl.sum(tl.abs(x + t), 0)
    tl.atomic_add(OUT, acc, mask=mask)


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
        out = torch.zeros(1, device=dev, dtype=x.dtype)
        BLOCK_SIZE = 1024
        nblocks = triton.cdiv(N, BLOCK_SIZE)
        _neg_l1_kernel[(nblocks,)](x, target, out, N, BLOCK_SIZE=BLOCK_SIZE)
        out = out / N
        return out


if __name__ == "__main__":
    x = torch.randn(64, 128)
    target = torch.randn(64, 128)
    ref = F.l1_loss(-x, target)
    cand = ModelNew(128, 128)(x, target)
    print("ref", ref.item())
    print("cand", cand.item())
    print("close", torch.allclose(ref, cand))
