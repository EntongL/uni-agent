import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def rmsnorm_kernel(x_ptr, out_ptr, eps, num_features, rows, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    row_stride = num_features * BLOCK
    for row in range(pid, rows, nprog):
        base = x_ptr + row * row_stride
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for f in range(0, num_features):
            offs = f * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(base + offs).to(tl.float32)
            acc += x * x
        rms = tl.sqrt(tl.sum(acc) / (num_features * BLOCK) + eps)
        for f in range(0, num_features):
            offs = f * BLOCK + tl.arange(0, BLOCK)
            x = tl.load(base + offs).to(tl.float32)
            y = x / rms
            tl.store(out_ptr + row * row_stride + offs, y.to(x_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        rows = x.numel() // self.num_features
        BLOCK = 1024
        grid = (256,)
        rmsnorm_kernel[grid](x, out, self.eps, self.num_features, rows, BLOCK=BLOCK)
        return out
