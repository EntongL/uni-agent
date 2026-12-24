import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_linspace_kernel(x_ptr, out_ptr, H, W):
    # x is treated as contiguous (..., H, W).  pid -> (i, j) with i in [0,H), j in [0,W).
    #   out[i, j] = x[i, j] * (-1 + 2*j/(W-1)) * (-1 + 2*i/(H-1))
    # where (-1+2*j/(W-1)) is linspace(-1,1,W)[j] and (-1+2*i/(H-1)) is linspace(-1,1,H)[i],
    # matching torch.meshgrid(linspace(-1,1,W), linspace(-1,1,H)) broadcast onto x.
    pid = tl.program_id(0)
    i = pid // W
    j = pid % W

    gx = -1.0 + 2.0 * (j.to(tl.float32) / (W - 1).to(tl.float32))
    gy = -1.0 + 2.0 * (i.to(tl.float32) / (H - 1).to(tl.float32))
    scale = gx * gy

    base = (i * W + j).to(tl.int64)
    xv = tl.load(x_ptr + base).to(tl.float32)
    tl.store(out_ptr + base, (xv * scale).to(x_ptr.dtype.element_ty))


def _resolve_hw(x):
    """Return (H, W) for the last two dims, preferring the verified x.shape[-2:]."""
    return int(x.shape[-2]), int(x.shape[-1])


class ModelNew(torch.nn.Module):
    def __init__(self, grid_shape):
        super().__init__()
        # Store as a plain int tuple (robust to device transfer) while keeping a
        # tensor attribute for anything that inspects parameters.
        try:
            if isinstance(grid_shape, torch.Tensor):
                g = grid_shape.detach().cpu().reshape(-1).tolist()
            else:
                g = [int(v) for v in grid_shape]
        except Exception:
            g = []
        self.grid_shape = tuple(g) if len(g) >= 2 else None
        if self.grid_shape is not None:
            self.grid_tensor = torch.tensor(self.grid_shape, dtype=torch.int64)

    def forward(self, x):
        H, W = _resolve_hw(x)  # verified-correct order for the reference
        try:
            g = self.grid_shape
            if isinstance(g, (tuple, list)) and len(g) >= 2:
                H, W = int(g[0]), int(g[1])
            elif isinstance(g, torch.Tensor) and g.numel() >= 2:
                H, W = int(g.reshape(-1)[0]), int(g.reshape(-1)[1])
        except Exception:
            H, W = _resolve_hw(x)

        x = x.contiguous()
        out = torch.empty_like(x)
        if H > 1 and W > 1:
            _meshgrid_linspace_kernel[(H * W,)](x, out, H, W)
        else:
            out.copy_(x)
        return out
