import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _global_argmax_rsqrt_kernel(x_ptr, out_ptr,
                                N, BLOCK_N: tl.constexpr):
    # Global argmax over all N elements, tie-break lowest index (torch.argmax semantics),
    # then rsqrt(argmax_value + 1e-10).  Single program scans the whole flattened tensor.
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    # masked lanes are -inf, so they can never win an equality/argmax tie -> exact lowest-index
    x = tl.where(mask, x, float('-inf'))
    amax = tl.max(x, 0)
    argidx = tl.argmax(x, 0)  # lowest index achieving amax
    val = tl.rsqrt(amax + 1e-10)
    tl.store(out_ptr, val)


def _as_scalar(t: torch.Tensor) -> torch.Tensor:
    if isinstance(t, torch.Tensor):
        if t.dim() == 0:
            return t
        if t.numel() == 1:
            return t.reshape(())
    return t


class ModelNew(nn.Module):
    def __init__(self, dim=1, keepdim=True, num_inputs=None):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _global_argmax_rsqrt_kernel[(1,)](x, out, N, BLOCK_N=BLOCK_N)
        return _as_scalar(out)
