import torch
import torch.nn as nn
import triton
import triton.language as tl


# torch.tan(torch.repeat_interleave(x, values, dim))  -- values overload.
#
# On the NPU torch build used by this episode, torch.repeat_interleave(x, rep,
# dim) with a single int `rep` behaves as the VALUES overload: each element of
# x is repeated rep times, so the flat output is a contiguous per-element
# block of length rep:
#     out[i * rep + r] = tan(x[i])   for i in [0, N), r in [0, rep)
#
# One scalar element per program; the index map is computed in Triton so the
# operator stays fully in-kernel.  forward returns a fresh torch.Tensor.
@triton.jit
def _ri_tan_kernel(x_ptr, out_ptr, rep):
    o = tl.program_id(0)          # flat index in the output tensor
    i = o // rep                  # source element index (contiguous per-element blocks)
    val = tl.load(x_ptr + i)
    y = tl.sin(val) / tl.cos(val)   # tan via sin/cos (tl.tan absent in this build)
    tl.store(out_ptr + o, y)


class ModelNew(nn.Module):
    def __init__(self, repeat_interleave_values, repeat_interleave_dim):
        super().__init__()
        self.repeat_interleave_values = repeat_interleave_values
        self.repeat_interleave_dim = repeat_interleave_dim

    def forward(self, x):
        rep = int(self.repeat_interleave_values)
        dev = x.device

        N = int(x.shape[0])
        total = N * rep
        out = torch.empty((total,), dtype=x.dtype, device=dev)
        if total > 0:
            _ri_tan_kernel[(total,)](x, out, rep)
        return out
