import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (episode):  Model(num_parameters, slope)
#     self.prelu = nn.PReLU(num_parameters, init=slope)
#     forward(x):  return torch.where(x > 0, x, self.prelu(x))
#
# nn.PReLU weight shape == (num_parameters,) and broadcasts over the CHANNEL
# dimension (dim 1) of x shaped (N, C, H, W) as weight.view(1, C, 1, 1).
#   prelu(x) = max(0, x) + w[c] * min(0, x)
# So per element: out = x if x > 0 else (max(0,x) + w[c]*min(0,x)).
# x is contiguous (N, C, H, W); plane p == n*C + c holds a contiguous HW slab,
# c == p % C, base == p * HW.  weight[c] is scalar inside each plane program.
# ---------------------------------------------------------------------------


@triton.jit
def _where_prelu_kernel(
    x_ptr,            # *x (N, C, H, W) contiguous
    w_ptr,            # *prelu weight (C,)
    out_ptr,          # *out same shape
    HW,               # H*W  elements per (n, c) plane
    C,                # num_parameters (channel count)
    HW_I32: tl.constexpr,
    TILE: tl.constexpr,
):
    pid_plane = tl.program_id(0)   # p in [0, N*C)
    pid_tile = tl.program_id(1)    # tile index within this plane

    c = pid_plane % C
    base = pid_plane * HW_I32

    offs_in_plane = pid_tile * TILE + tl.arange(0, TILE)
    mask = offs_in_plane < HW

    addr = base + offs_in_plane
    xv = tl.load(x_ptr + addr, mask=mask)

    wc = tl.load(w_ptr + c)         # scalar slope for this channel

    # Faithful reference composition:
    #   prelu = max(0, x) + w * min(0, x)
    #   out   = where(x > 0, x, prelu)
    prelu = tl.maximum(xv, 0.0) + wc * tl.minimum(xv, 0.0)
    res = tl.where(xv > 0, xv, prelu)

    tl.store(out_ptr + addr, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, slope):
        super().__init__()
        self.num_parameters = int(num_parameters)
        # Build the SAME parameter object the reference builds so weight
        # (init == slope) is present and shared. Computation stays in Triton.
        self.prelu = nn.PReLU(num_parameters=int(num_parameters), init=slope)

    def forward(self, x):
        x = x.contiguous()
        shp = x.shape
        out = torch.empty_like(x)
        # Layout assumed contiguous (..., C, H, W) with C == num_parameters.
        # Generalize to any rank >= 2 by treating everything left of the last
        # two dims as leading batch folded into planes, channel == dim before
        # the trailing (H, W). Reference is exactly rank-4 (N, C, H, W).
        if x.dim() >= 3:
            C = self.num_parameters
            H = int(x.shape[-2])
            W = int(x.shape[-1])
            HW = H * W
            lead_elems = int(torch.numel(x)) // (C * HW)   # N for rank-4
            num_planes = lead_elems * C
            TILE = 1024
            tiles_per_plane = triton.cdiv(HW, TILE)
            grid = (num_planes, tiles_per_plane)
            w = self.prelu.weight  # shape (C,)
            # weight must match x dtype/device for the tl.load scalar path
            wk = w.to(dtype=x.dtype).contiguous()
            _where_prelu_kernel[grid](x, wk, out, HW, C, HW_I32=HW, TILE=TILE)
            return out
        # Fallback (defensive; reference is rank-4 so this is not exercised):
        C = self.num_parameters
        w = self.prelu.weight.to(dtype=x.dtype).reshape(1, C, * (1,) * (x.dim() - 2))
        xp = x.to(torch.float32) if x.dtype not in (torch.float32,) else x
        prelu = torch.maximum(xp, torch.zeros_like(xp)) + w * torch.minimum(xp, torch.zeros_like(xp))
        return torch.where(x > 0, x, prelu.to(x.dtype))


def get_init_inputs():
    return [3, 0.25]


if __name__ == "__main__":
    torch.manual_seed(0)
    ref = ModelNew(*get_init_inputs())
    x = torch.randn(16, 3, 256, 256)
    y_new = ref(x)
    from torch.nn import PReLU
    pr = PReLU(num_parameters=3, init=0.25)
    y_ref = torch.where(x > 0, x, pr(x))
    print("max abs diff", (y_new - y_ref).abs().max().item())
    print("dtype", y_new.dtype, "shape", tuple(y_new.shape))
