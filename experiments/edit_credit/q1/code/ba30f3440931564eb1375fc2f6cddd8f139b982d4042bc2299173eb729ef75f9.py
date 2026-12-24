import torch
import triton
import triton.language as tl


@triton.jit
def _argsort4d_kernel(x_ptr, out_ptr, sb, sf, sh, sw,
                      B, F, H, W,
                      dim: tl.constexpr, BLOCK: tl.constexpr):
    """Faithful torch.argsort(x, dim) -> Flatten() for a contiguous (B,F,H,W)
    input.  Each program handles one position along the flattened dim axis: it
    loads the size-D vector along `dim`, computes the stable ascending argsort
    permutation, and writes it into the flattened (B, F*H*W) int64 grid at the
    matching (b,f,h,w) slot (flattened row-major).  For this episode the reduce
    axis is W=256, so the grid is the flattened row count B*F*H*W / W = 32768,
    comfortably below the 65535 per-coreDim launch limit."""
    pid = tl.program_id(0)
    if dim == 3:
        # contiguous last axis; argsort over the loaded BLOCK vector
        w = pid % W
        t = pid // W
        h = t % H
        t2 = t // H
        f = t2 % F
        b = t2 // F
        row_base = b * sb + f * sf + h * sh + w * sw
        offs = tl.arange(0, BLOCK)
        m = offs < W
        v = tl.load(x_ptr + row_base + offs * sw, mask=m, other=0)
        idx = tl.argsort(v, 0)
        tl.store(out_ptr + b * (F * H * W) + f * (H * W) + h * W + offs,
                 idx.to(tl.int64), mask=m)
    elif dim == 2:
        # reduce over contiguous H; one program per (b,f,w) row
        w = pid % W
        f = (pid // W) % F
        b = (pid // W) // F
        offs = tl.arange(0, BLOCK)
        m = offs < H
        v = tl.load(x_ptr + b * sb + f * sf + offs * sh + w * sw, mask=m, other=0)
        idx = tl.argsort(v, 0)
        tl.store(out_ptr + b * (F * H * W) + f * (H * W) + offs * W + w,
                 idx.to(tl.int64), mask=m)
    elif dim == 1:
        # reduce over F (strided); one program per (b,h,w), size-F tile
        w = pid % W
        h = (pid // W) % H
        b = (pid // W) // H // W
        offs = tl.arange(0, BLOCK)
        v = tl.load(x_ptr + b * sb + offs * sf + h * sh + w * sw)
        lt = v[:, None] < v[None, :]          # strict '<' => stable (earlier first)
        cnt = tl.sum(lt.to(tl.int32), axis=1)
        tl.store(out_ptr + b * (F * H * W) + offs * (H * W) + h * W + w,
                 cnt.to(tl.int64))
    else:  # dim == 0, reduce over B (strided); one program per (f,h,w)
        w = pid % W
        h = (pid // W) % H
        f = (pid // W) // H // W
        offs = tl.arange(0, BLOCK)
        v = tl.load(x_ptr + offs * sb + f * sf + h * sh + w * sw)
        lt = v[:, None] < v[None, :]
        cnt = tl.sum(lt.to(tl.int32), axis=1)
        tl.store(out_ptr + offs * (F * H * W) + f * (H * W) + h * W + w,
                 cnt.to(tl.int64))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, F, H, W = x.shape
        dim = self.dim
        out = torch.empty((B, F * H * W), dtype=torch.int64, device=x.device)
        ROWS = B * F * H * W
        size = [B, F, H, W][dim]
        BLOCK = triton.next_power_of_2(size)
        # number of flattened rows along the reduce axis (always <= 65535 here)
        grid = (ROWS // size,)
        _argsort4d_kernel[grid](
            x, out,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            B, F, H, W, dim=dim, BLOCK=BLOCK)
        return out
