import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(X, M, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid * N
    m = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=float('-inf'))
        m = tl.maximum(m, v)
    tl.store(M + pid, tl.max(m))


@triton.jit
def _fill_kernel(X, M, N, mask_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    threshold = tl.load(M + pid) * max_value
    base = X + pid * N
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(base + idx, mask=mask, other=0.0)
        out = tl.where(v > threshold, mask_value, v)
        tl.store(base + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.mask_value = mask_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = x.shape[1]
        N = x.shape[2] * x.shape[3]
        out = torch.empty_like(x)
        out.copy_(x)
        planes = B * C
        M = torch.empty(planes, device=x.device, dtype=torch.float32)
        _amax_kernel[(planes,)](x, M, N, BLOCK=1024)
        _fill_kernel[(planes,)](out, M, N, self.mask_value, self.max_value, BLOCK=1024)
        return out
