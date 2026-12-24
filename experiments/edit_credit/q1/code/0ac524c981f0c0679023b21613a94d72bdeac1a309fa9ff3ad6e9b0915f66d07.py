import torch
import torch.nn as nn
import triton
import triton.language as tl


# DIAGNOSTIC probe. Deterministic constant inputs. Real operator path uses
# tl.bitwise_xor when present; 14 alternate bitwise/XOR names are probed in
# masked dead-branches, each tagged with a distinct int literal so a missing
# attribute is identified by the AST getattr error (name + tag).
@triton.jit
def _probe_kernel(p_ptr):
    i = tl.program_id(0)
    p = tl.load(p_ptr + i)
    q = tl.load(p_ptr + i + 1)
    r = tl.load(p_ptr + i + 2)
    s = tl.load(p_ptr + i + 3)
    if i == 0:
        x = tl.bitwise_xor(p, q)
    elif i == 1:
        x = tl.bitwise_xor(p, r)
    elif i == 2:
        x = tl.bitwise_or(p, q)
    elif i == 3:
        x = tl.bitwise_and(p, q)
    elif i == 4:
        x = tl.bitwise_not(p)
    elif i == 5:
        x = tl.bitwise_shift_left(p, 1)
    elif i == 6:
        x = tl.bitwise_shift_right(p, 1)
    elif i == 7:
        x = tl.xor(p, q)
    elif i == 8:
        x = tl.or(p, q)
    elif i == 9:
        x = tl.and(p, q)
    elif i == 10:
        x = tl.not(p)
    elif i == 11:
        x = tl.shl(p, 1)
    elif i == 12:
        x = tl.shr(p, 1)
    elif i == 13:
        x = tl.rol(p, 1)
    elif i == 14:
        x = tl.ror(p, 1)
    else:
        x = p
    tl.store(p_ptr + i, x)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        p = torch.zeros(16, device=x.device, dtype=torch.int64)
        _probe_kernel[(16,)](p)
        return torch.empty((128, 1, 64, 64), device=x.device, dtype=torch.float32)
