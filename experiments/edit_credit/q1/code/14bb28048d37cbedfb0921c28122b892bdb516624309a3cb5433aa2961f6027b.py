import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_kernel(X, OUT, N, M, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < M
    col = offs % N
    row = offs // N
    vals = tl.load(X + offs, mask=mask, other=float("-inf"))
    fidx = col.to(tl.float32)
    key = vals * N + fidx
    skey = tl.sort(key)
    same = tl.sum(tl.where((skey == key) & (fidx < tl.min(key)), 1.0, 0.0), 0)
    pos = fidx - same
    tl.store(OUT + offs, tl.sin(pos), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        N = x.shape[-1]
        M = x.numel()
        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)
        _argsort_sin_kernel[(1,)](x, out, N, M, BLOCK_SIZE=triton.next_power_of_2(M))
        return out
