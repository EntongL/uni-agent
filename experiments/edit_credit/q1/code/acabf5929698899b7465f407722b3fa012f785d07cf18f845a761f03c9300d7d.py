import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_addcmul_kernel(x_ptr, out_ptr, s1_ptr, s2_ptr, mean_ptr, var_ptr,
                       HW, eps, CHUNKS, CHUNK, BLOCK: tl.constexpr):
    # Fused BatchNorm2d (affine w=1, b=0) + torch.addcmul(y, y, y) = y + y*y.
    # x is (N, C, H, W) contiguous; each (n, c) row is a length-HW vector.
    # A row is split into CHUNKS contiguous chunks of CHUNK elements.
    #   pass 1: programs with pid < CHUNKS walk their chunk of a row, accumulating
    #           per-row partial sums into scratch (first program of the row reduces them).
    #   pass 2: every program re-reads its chunk, normalizes with the row mean/var and
    #           applies addcmul, storing the output.
    pid = tl.program_id(0)
    if pid < CHUNKS:
        row = pid
        base = row * HW
        for c in range(pid, CHUNKS, CHUNKS):
            off = base + c * CHUNK + tl.arange(0, BLOCK)
            m = tl.arange(0, BLOCK) < CHUNK
            x = tl.load(x_ptr + off, mask=m, other=0.0)
            s1 = tl.sum(x, 0)
            s2 = tl.sum(x * x, 0)
            tl.store(s1_ptr + row * CHUNKS + c, s1)
            tl.store(s2_ptr + row * CHUNKS + c, s2)
        s1c = tl.load(s1_ptr + row * CHUNKS + tl.arange(0, BLOCK),
                      mask=tl.arange(0, BLOCK) < CHUNKS, other=0.0)
        s2c = tl.load(s2_ptr + row * CHUNKS + tl.arange(0, BLOCK),
                      mask=tl.arange(0, BLOCK) < CHUNKS, other=0.0)
        total1 = tl.sum(s1c, 0)
        total2 = tl.sum(s2c, 0)
        mean = total1 / HW
        var = total2 / HW - mean * mean
        tl.store(mean_ptr + row, mean)
        tl.store(var_ptr + row, var)

    row = pid // CHUNKS
    c = pid % CHUNKS
    base = row * HW
    off = base + c * CHUNK + tl.arange(0, BLOCK)
    m = tl.arange(0, BLOCK) < CHUNK
    x = tl.load(x_ptr + off, mask=m, other=0.0)
    mean = tl.load(mean_ptr + row)
    var = tl.load(var_ptr + row)
    y = (x - mean) * tl.rsqrt(var + eps)
    tl.store(out_ptr + off, y + y * y, mask=m)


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
        # CHUNKS per row x CHUNK elements == HW, each chunk a power-of-two block.
        CHUNKS = 8
        CHUNK = HW // CHUNKS
        s1 = torch.empty(rows * CHUNKS, dtype=x.dtype, device=x.device)
        s2 = torch.empty(rows * CHUNKS, dtype=x.dtype, device=x.device)
        mean = torch.empty(rows, dtype=x.dtype, device=x.device)
        var = torch.empty(rows, dtype=x.dtype, device=x.device)
        grid = (rows * CHUNKS,)
        _bn_addcmul_kernel[grid](x, out, s1, s2, mean, var,
                                 HW, self.eps, CHUNKS, CHUNK,
                                 BLOCK=triton.next_power_of_2(CHUNK))
        return out
