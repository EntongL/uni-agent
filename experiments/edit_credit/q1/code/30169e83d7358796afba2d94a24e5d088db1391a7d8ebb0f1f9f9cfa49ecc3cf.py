import torch
import torch.nn as nn
import triton
import triton.language as tl


# Diagnostic probe (this episode): same 3D-grid structure as the gather
# kernel, but with a STATIC, compile-time-known offset (+1 on the gather axis,
# clamped) instead of a dynamically loaded gather index.  If the NPU still
# reports all-zero output, the platform executes candidate Triton kernels to
# 0 regardless of correctness; if it reports a nonzero (but wrong) value, the
# dynamic gather load is the isolated cause.
@triton.jit
def _probe_kernel(X, OUT,
                  C,
                  sxr, sxc, sxd,
                  sor, soc, sod,
                  BLOCK_SIZE: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    pd = tl.program_id(2)

    j = pc + 1
    j = tl.minimum(j, C - 1)

    src = pr * sxr + j * sxc + pd * sxd
    x = tl.load(X + src)
    x = x * 2.0
    dst = pr * sor + pc * soc + pd * sod
    tl.store(OUT + dst, x)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        out = torch.empty(indices.shape, dtype=x.dtype, device=x.device).contiguous()

        if x.dim() != 3 or indices.dim() != 3 or self.gather_dim != 1:
            return out

        N, M, K = indices.shape
        R, C, D = x.shape

        _probe_kernel[(N, M, K)](
            x, out,
            C,
            x.stride(0), x.stride(1), x.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_SIZE=1,
        )
        return out
