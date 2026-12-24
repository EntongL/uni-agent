import torch
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(X, Out, R, BLOCK: tl.constexpr):
    # torch.repeat_interleave(x, R, dim=0) repeated along dim 0 of an n-D tensor.
    # Flatten both tensors contiguously: output element `global` copies input
    # element `global // R` (every input element is repeated R consecutive times).
    # Both tensors are contiguous, so a flat gather over the linear index is exact.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    src = offs // R
    val = tl.load(X + src)
    tl.store(Out + offs, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_times):
        super().__init__()
        self.repeat_times = repeat_times

    def forward(self, x):
        R = self.repeat_times
        x = torch.clone(x)
        shape = x.shape
        n0 = shape[0]
        # Reference output shape: repeat the leading dim, keep the rest.
        out_shape = (n0 * R, *shape[1:])
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        total = out.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _repeat_interleave_kernel[grid](x, out, R, BLOCK=BLOCK)
        return out
