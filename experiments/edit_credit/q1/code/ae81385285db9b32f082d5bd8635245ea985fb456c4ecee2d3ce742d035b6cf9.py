import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _rsqrt_kernel(In, Out, N):
    idx = tl.program_id(0)
    val = tl.load(In + idx)
    result = tl.rsqrt(val.to(tl.float32) + 1e-10)
    tl.store(Out + idx, result)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        idx = torch.argmax(x, dim=self.dim, keepdim=self.keepdim)
        out = torch.empty(idx.shape, dtype=x.dtype, device=x.device)
        n = out.numel()
        _rsqrt_kernel[(triton.cdiv(n, 256),)](idx.float(), out, n)
        return out
