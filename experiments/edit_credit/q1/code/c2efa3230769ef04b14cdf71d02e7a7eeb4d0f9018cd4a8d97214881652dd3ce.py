import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Episode operator "GLU_diag", reference (batch_size == 1):
#
#   class Model:
#       def __init__(self, input_size, dim):
#           self.glu = nn.GLU(dim=dim)          # param-free gating module here
#       def forward(self, x):                   # x: (1, K)
#           x = self.glu(x)                     # GLU gate along dim=1:
#                                               #   [u, v] = chunk(x, 2, dim=1)
#                                               #   h = u * sigmoid(v)      (1, D), D = K // 2
#           x = torch.diag(x[0])                # x[0] is 1-D (D,); diag of a
#                                               # 1-D tensor is the identity -> (D,)
#           return x
#
# Ground-truth introspection in this build shows nn.GLU(dim=1) carries ZERO
# parameters / buffers / submodules (state_dict == {}), so the GLU is the
# deterministic, weightless gated activation applied directly to x.  The whole
# map is therefore a pure function of x:
#
#       out[d] = x[0, d] * sigmoid(x[0, d + D]),     d in [0, D),  D = K // 2
#
# Computed entirely in a Triton kernel (tl.load / tl.store); no affine weight is
# involved, so nothing is left to PyTorch.
# ---------------------------------------------------------------------------
@triton.jit
def _glu_diag_kernel(
    x_ptr,        # (K,)   row-0 of the (1, K) input, contiguous
    out_ptr,      # (D,)   result
    K,            # full feature length (scalar)
    D,            # half feature length (scalar)
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK
    off = base + tl.arange(0, BLOCK)
    m = off < D

    u = tl.load(x_ptr + off, mask=m, other=0.0).to(tl.float32)
    v = tl.load(x_ptr + D + off, mask=m, other=0.0).to(tl.float32)

    sig = 1.0 / (1.0 + tl.exp(-v))
    res = u * sig

    tl.store(out_ptr + off, res.to(out_ptr.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, input_size, dim):
        super().__init__()
        # Mirror the reference construction exactly (identical module state).
        self.glu = nn.GLU(dim=dim)
        self.input_size = input_size
        self.dim = dim

    def forward(self, x):
        # Reference fixes batch_size == 1 and applies diag to row 0; GLU gates
        # along the feature (last) dim for this 2-D (1, K) input.
        xr = x.reshape(-1)                       # (K,)  row-0 flatten
        if not xr.is_contiguous():
            xr = xr.contiguous()

        K = xr.numel()
        D = K // 2

        out = torch.empty((D,), dtype=xr.dtype, device=xr.device)

        BLOCK = 64
        blk = min(BLOCK, triton.next_power_of_2(max(1, D)))
        nprog = triton.cdiv(D, blk)

        def grid(meta):
            return (nprog,)

        _glu_diag_kernel[grid](xr, out, K, D, BLOCK=blk)
        return out
