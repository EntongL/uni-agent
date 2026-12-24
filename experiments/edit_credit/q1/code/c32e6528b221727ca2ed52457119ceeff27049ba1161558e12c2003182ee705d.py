import torch
import triton
import triton.language as tl


@triton.jit
def _argsort_sin_row_kernel(X, OUT, N, M, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + r * N + offs, mask=mask, other=float("-inf"))
    fidx = offs.to(tl.float32)
    key = vals * N + fidx
    skey = tl.sort(key)
    same = tl.sum(tl.where((skey == key) & (fidx < tl.min(key)), 1.0, 0.0), 0)
    pos = fidx - same
    tl.store(OUT + r * N + offs, tl.sin(pos), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        shp = list(x.shape)
        N = shp[-1]
        M = int(torch.numel(x)) // N
        out = torch.empty(shp, dtype=torch.int64, device=x.device)
        _argsort_sin_row_kernel[(M,)](x, out, N, M, BLOCK_SIZE=triton.next_power_of_2(N))
        return out
