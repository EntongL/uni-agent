import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(x_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    x = x.to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    y = x * rstd
    tl.store(out_ptr + row * N + cols, y.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        if isinstance(normalized_shape, (tuple, list)):
            self.normalized_shape = int(normalized_shape[-1])
        else:
            self.normalized_shape = int(normalized_shape)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = self.normalized_shape
        eps = self.eps
        shape = x.shape
        x2 = x.reshape(-1, N)
        out = torch.empty_like(x2)
        BLOCK = triton.next_power_of_2(N)
        grid = (x2.shape[0],)
        _rmsnorm_kernel[grid](x2, out, N, eps, BLOCK=BLOCK)
        return out.reshape(shape)
