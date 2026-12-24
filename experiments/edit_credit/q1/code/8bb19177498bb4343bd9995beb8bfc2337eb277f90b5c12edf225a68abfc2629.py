import torch
import torch.nn as nn
import triton
import triton.language as tl


# ============================================================================
# Operator:  out = torch.max( PReLU(x), dim=1 )
#   x : (N, C, H, W) contiguous float
#   PReLU(x)[n,c,h,w] = max(0,x) + w[c]*min(0,x)
#   torch.max(pre, dim=1) collapses the channel axis c -> out : (N, H, W)
#   out[n,h,w] = max over c of ( max(0,x[n,c,h,w]) + w[c]*min(0,x[n,c,h,w]) )
#
# Flat layout of x :  ((n*C + c)*HW + h*W + w)   where HW = H*W.
# For fixed (n, h, w) the channel axis c is STRIDED by HW (non-contiguous).
# Each program owns one output position (n, h, w) and reduces over c with the
# per-channel weight w[c].  This is the literal reference computation, computed
# entirely in Triton (tl.load / tl.store).
# ============================================================================
@triton.jit
def _prelu_max_channel_kernel(x_ptr, w_ptr, out_ptr,
                              C, HW, W,
                              BLOCK_C: tl.constexpr):
    # one program per (n, h, w); N*HW output slots
    o = tl.program_id(0) * tl.num_programs(1) + tl.program_id(1)
    # decompose o over (N, H, W): o = n*HW + h*W + w
    # N is unknown here; recover via HW = H*W and o layout.  We instead pass a
    # flat (n, p) where p = h*W + w in [0, HW).
    n = o // HW
    p = o - n * HW          # p = h*W + w

    co = tl.arange(0, BLOCK_C)
    cmask = co < C
    # x[n, c, p] flat = (n*C + c)*HW + p
    addr = (n * C + co) * HW + p
    xv = tl.load(x_ptr + addr, mask=cmask, other=float("-inf"))
    wv = tl.load(w_ptr + co, mask=cmask, other=0.0)
    pos = tl.maximum(xv, 0.0)
    neg = tl.minimum(xv, 0.0)
    y = pos + wv * neg
    y = tl.where(cmask, y, float("-inf"))
    m = tl.max(y)
    tl.store(out_ptr + o, m)


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super().__init__()
        self.prelu = nn.PReLU(num_parameters=num_parameters)
        self.num_parameters = num_parameters

    def forward(self, x):
        x = x.contiguous()
        w = self.prelu.weight
        if x.dim() == 4:
            N, C, H, W = x.shape
            HW = H * W
            out = torch.empty((N, HW), dtype=x.dtype, device=x.device)
            BLOCK_C = triton.next_power_of_2(max(C, 1))
            # grid dim0 <= 65535, dim1 <= 65535: split N*HW into two axes.
            dim1 = min(triton.next_power_of_2(HW), 65536)
            dim1 = 1 << (dim1.bit_length() - 1) if dim1 > 1 else 1
            dim0 = triton.cdiv(N * HW, dim1)
            _prelu_max_channel_kernel[(dim0, dim1)](
                x, w, out, C, HW, W, BLOCK_C=BLOCK_C)
            return out.reshape(N, H, W)
        # Non-4-D fallback: faithful reference via torch PReLU then dim-1 max.
        pre = torch.nn.functional.prelu(x, w.to(x.dtype))
        return torch.max(pre, dim=1)
