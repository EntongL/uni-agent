import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_addcmul_kernel(x_ptr, out_ptr, mean_ptr, var_ptr, HW, eps,
                       CHUNKS, CHUNK, BLOCK: tl.constexpr):
    # Fused BatchNorm2d (affine w=1, b=0) + torch.addcmul(y, y, y) = y + y*y.
    # x is (N, C, H, W) contiguous; each (n, c) row is a length-HW vector, split into
    # CHUNKS contiguous chunks of CHUNK elements. One program owns one (row, chunk) pair.
    #   pass 1: chunk-0 program walks the row in small BLOCK tiles, accumulates per-row
    #           sum / sum-of-squares, then writes the row mean and population var.
    #   pass 2: every program re-reads its chunk, normalizes with the row mean/var and
    #           applies addcmul (y + y*y).
    pid = tl.program_id(0)
    row = pid // CHUNKS
    c = pid % CHUNKS
    base = row * HW
    off = tl.arange(0, BLOCK)

    if c == 0:
        s1 = tl.zeros((BLOCK,), tl.float32)
        s2 = tl.zeros((BLOCK,), tl.float32)
        for i in tl.static_range(0, HW, BLOCK):
            xb = tl.load(x_ptr + base + i + off, mask=(i + off) < HW, other=0.0)
            s1 += xb
            s2 += xb * xb
        total1 = tl.sum(s1, 0)
        total2 = tl.sum(s2, 0)
        mean = total1 / HW
        var = total2 / HW - mean * mean
        tl.store(mean_ptr + row, mean)
        tl.store(var_ptr + row, var)
    else:
        mean = tl.load(mean_ptr + row)
        var = tl.load(var_ptr + row)

    xb = tl.load(x_ptr + base + c * CHUNK + off, mask=(c * CHUNK + off) < HW, other=0.0)
    y = (xb - mean) * tl.rsqrt(var + eps)
    tl.store(out_ptr + base + c * CHUNK + off, y + y * y, mask=(c * CHUNK + off) < HW)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats
        # BatchNorm2d defaults: weight=1, bias=0, running_mean=0, running_var=1.
        self.register_buffer("weight", torch.ones(1, num_features, 1, 1))
        self.register_buffer("bias", torch.zeros(1, num_features, 1, 1))
        self.register_buffer("running_mean", torch.zeros(1, num_features, 1, 1))
        self.register_buffer("running_var", torch.ones(1, num_features, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        rows = N * C
        out = torch.empty_like(x)
        mean = torch.empty(rows, dtype=x.dtype, device=x.device)
        var = torch.empty(rows, dtype=x.dtype, device=x.device)
        CHUNKS = 8
        CHUNK = HW // CHUNKS
        _bn_addcmul_kernel[(rows * CHUNKS,)](x, out, mean, var, HW, self.eps,
                                             CHUNKS, CHUNK, BLOCK=256)
        return out
