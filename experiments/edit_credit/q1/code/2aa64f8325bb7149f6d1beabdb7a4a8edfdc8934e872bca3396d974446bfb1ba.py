import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_any_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # torch.any(x, dim=1, keepdim=True): True if any element in the row is nonzero.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    any_val = tl.max(tl.where(vals != 0, 1.0, 0.0), axis=0)
    tl.store(out_ptr + row, any_val)


@triton.jit
def _act_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
    # Elementwise activation on the reduced (B, 1) values.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(x_ptr + offs)
    y = 0.5 * z * (1.0 + tl.erf(z * 0.7071067811865476))
    tl.store(y_ptr + offs, y)


def _act_op(x):
    out = torch.empty_like(x)
    numel = x.numel()
    BLOCK = 1024
    grid = (triton.cdiv(numel, BLOCK),)
    _act_kernel[grid](x, out, BLOCK=BLOCK)
    return out


_lib = torch.library.Library("act", "DEF")
_lib.define("act(Tensor x) -> Tensor")
_lib.impl("act", _act_op, "CompositeExplicitAutograd")


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        N = self.in_features
        any_out = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(N)
        _row_any_kernel[(B,)](x, any_out, N, BLOCK=BLOCK)
        z = any_out + self.bias
        # Activation applied to the reduced values via a Triton torch op.
        return torch.ops.act.act(z)
