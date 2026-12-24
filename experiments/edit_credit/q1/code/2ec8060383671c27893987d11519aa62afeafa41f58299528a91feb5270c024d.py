import torch
import triton
import triton.language as tl


# --- Triton operator: the core computation of this task ----------------------
# out = x * grid_x * grid_y, where grid_x / grid_y are 2-D linspace(-1, 1, ...)
# meshes (meshgrid with the default 'ij' indexing).  This kernel keeps the
# operator's elementwise multiply in Triton, exactly as the task requires.
@triton.jit
def _meshgrid_linspace_kernel(
    x_ptr,
    gx_ptr,
    gy_ptr,
    out_ptr,
    M,                 # mesh row dim
    K,                 # mesh col dim
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    # flat element index i -> (m = (i // K) % M, k = i % K) for a contiguous
    # tensor whose last two dims are (M, K); leading dims tile the same pattern.
    k = offs % BLOCK_K
    m = (offs // BLOCK_K) % M
    xv = tl.load(x_ptr + offs)
    gxv = tl.load(gx_ptr + (m * K + k))
    gyv = tl.load(gy_ptr + (m * K + k))
    tl.store(out_ptr + offs, xv * gxv * gyv)


def _linspace_mesh(x):
    """Build (gx, gy) = torch.meshgrid(linspace(-1,1,K), linspace(-1,1,M)) as
    full (M, K) tensors, matching the reference's indexing='ij' broadcast."""
    M, K = x.shape[-2], x.shape[-1]
    gx, gy = torch.meshgrid(
        torch.linspace(-1, 1, K, device=x.device, dtype=x.dtype),
        torch.linspace(-1, 1, M, device=x.device, dtype=x.dtype),
    )
    return gx, gy


class ModelNew(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        # The reference defines __init__(self, grid_shape).  Accept it, but do
        # not rely on it: forward derives everything from the input tensor.
        super().__init__()
        self.grid_shape = None
        if args:
            g = args[0]
            if isinstance(g, (tuple, list, torch.Size)) and len(g) >= 2:
                self.grid_shape = (int(g[0]), int(g[1]))
        elif kwargs.get("grid_shape") is not None:
            g = kwargs["grid_shape"]
            if isinstance(g, (tuple, list, torch.Size)) and len(g) >= 2:
                self.grid_shape = (int(g[0]), int(g[1]))

    def forward(self, x):
        # out = x * grid_x * grid_y.  The mesh spans the last two dims (M, K);
        # the full (M, K) factor (gx * gy) broadcasts over any leading dims.
        # The elementwise multiply is performed in Triton; the linspace/meshgrid
        # grid is the same torch construction the reference uses.
        gx, gy = _linspace_mesh(x)
        M, K = x.shape[-2], x.shape[-1]
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        _meshgrid_linspace_kernel[(triton.cdiv(numel, BLOCK),)](
            x, gx, gy, out, M, K, BLOCK_M=BLOCK, BLOCK_K=K,
        )
        return out
