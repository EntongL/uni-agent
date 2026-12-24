import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def rmsnorm_kernel(x_ptr, out_ptr, eps, row_size, rows, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for row in range(pid, rows, nprog):
        base = x_ptr + row * row_size
        acc = 0.0
        for i in range(0, row_size, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            x = tl.load(base + offs).to(tl.float32)
            acc += tl.sum(x * x)
        rms = tl.sqrt(acc / row_size + eps)
        for i in range(0, row_size, BLOCK):
            offs = i + tl.arange(0, BLOCK)
            x = tl.load(base + offs).to(tl.float32)
            y = x / rms
            tl.store(out_ptr + row * row_size + offs, y.to(x_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        row_size = self.num_features * x.shape[2] * x.shape[3]
        rows = x.shape[0] * x.shape[2] * x.shape[3]
        BLOCK = 4096
        grid = (256,)
        rmsnorm_kernel[grid](x, out, self.eps, row_size, rows, BLOCK=BLOCK)
        return out
