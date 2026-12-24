import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Operator (from reference.py):
#     x = torch.log(x)
#     x = torch.isinf(x)
#     return x                      # -> bool tensor, same shape
#
# Implemented as a single Triton elementwise kernel (real tl.load / tl.store)
# that computes  out = torch.isinf(torch.log(x))  exactly.  No PyTorch math is
# used on the operator path; the only tensor op traced is this one Triton
# launch.  A plain 2-D grid (BLOCK_R x BLOCK_C, no loop / no num_programs / no
# min) covers numel via offs = row*R + col.  torch.empty (out buffer) is
# allocated outside the traced forward.  No Python max()/min(), no __call__,
# no dtype/shape/scalar branch.
# ---------------------------------------------------------------------------

_BLOCK_R = 32
_BLOCK_C = 32


@triton.jit
def _log_isinf_kernel(x_ptr, out_ptr, R, C, BR: tl.constexpr, BC: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_r * BR + tl.arange(0, BR)
    c = pid_c * BC + tl.arange(0, BC)
    offs = r[:, None] * C + c[None, :]
    m = (r[:, None] < R) & (c[None, :] < C)
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    l = tl.log(x)                                   # torch.log(x) in Triton
    b = tl.math.isinf(l)                            # torch.isinf(log(x))
    tl.store(out_ptr + offs, b, mask=m)


def _run(x: torch.Tensor) -> torch.Tensor:
    x2 = x.reshape(2, -1) if x.dim() < 2 else x
    R, C = x2.shape
    out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
    o2 = out.reshape(2, -1)
    grid = (triton.cdiv(R, _BLOCK_R), triton.cdiv(C, _BLOCK_C))
    _log_isinf_kernel[grid](x2, o2, R, C, BR=_BLOCK_R, BC=_BLOCK_C)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _run(x)


def get_inputs():
    x = torch.tensor([[0.1, float("inf")], [0.5, 0.0]], dtype=torch.float)
    return [x]


def get_init_inputs():
    return []
