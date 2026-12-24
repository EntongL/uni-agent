import torch
import triton
import triton.language as tl


@triton.jit
def _amax_kernel(X, M, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one (batch, channel) plane of size H x W.
    # Compute the max over the plane.
    h = tl.cdiv(H, BLOCK)
    w = tl.cdiv(W, BLOCK)
    m = tl.full([1], float('-inf'), dtype=tl.float32)
    for i in range(0, h):
        for j in range(0, w):
            offs = (i * BLOCK + tl.arange(0, BLOCK)) * W + (j * BLOCK + tl.arange(0, BLOCK))
            mask = (i * BLOCK + tl.arange(0, BLOCK))[:, None] < H
            mask = mask & ((j * BLOCK + tl.arange(0, BLOCK))[None, :] < W)
            ptr = X + pid * H * W + offs
            v = tl.load(ptr, mask=mask, other=float('-inf'))
            m = tl.maximum(m, tl.max(v))
    tl.store(M + pid, m)


@triton.jit
def _fill_kernel(X, M, H, W, mask_value, max_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    threshold = tl.load(M + pid) * max_value
    h = tl.cdiv(H, BLOCK)
    w = tl.cdiv(W, BLOCK)
    for i in range(0, h):
        for j in range(0, w):
            offs = (i * BLOCK + tl.arange(0, BLOCK)) * W + (j * BLOCK + tl.arange(0, BLOCK))
            mask = (i * BLOCK + tl.arange(0, BLOCK))[:, None] < H
            mask = mask & ((j * BLOCK + tl.arange(0, BLOCK))[None, :] < W)
            ptr = X + pid * H * W + offs
            v = tl.load(ptr, mask=mask, other=0.0)
            out = tl.where(v > threshold, mask_value, v)
            tl.store(ptr, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_dim, mask_value, max_value):
        super().__init__()
        self.mask_value = mask_value
        self.max_value = max_value

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        C = x.shape[1]
        H = x.shape[2]
        W = x.shape[3]
        out = torch.empty_like(x)
        out.copy_(x)
        planes = B * C
        M = torch.empty(planes, device=x.device, dtype=torch.float32)
        _amax_kernel[(planes,)](x, M, H, W, BLOCK=64)
        _fill_kernel[(planes,)](out, M, H, W, self.mask_value, self.max_value, BLOCK=64)
        return out
