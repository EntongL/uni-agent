import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _floor_silu_tile_kernel(x_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    xf = tl.load(x_ptr + offs)
    xi = xf.to(tl.int32)
    ri = xi.to(tl.float32)
    d = xf - ri
    dneg = (d >= 0.0).to(tl.float32) * (-d)
    flo = ri - dneg
    sig = tl.sigmoid(flo)
    tl.store(out_ptr + offs, flo * sig)


@triton.jit
def _floor_silu_loop_kernel(x_ptr, out_ptr, NUM_PROGS, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    for o in tl.range(0, NUM_PROGS):
        offs = base + o * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        xf = tl.load(x_ptr + offs)
        xi = xf.to(tl.int32)
        ri = xi.to(tl.float32)
        d = xf - ri
        dneg = (d >= 0.0).to(tl.float32) * (-d)
        flo = ri - dneg
        sig = tl.sigmoid(flo)
        tl.store(out_ptr + offs, flo * sig)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(x) or not x.is_floating_point() or x.dtype.itemsize != 4:
            raise RuntimeError("kernel_code requires a finite fp32 tensor for ModelNew")
        xflat = x.reshape(-1)
        total = int(xflat.numel())
        if total == 0:
            return torch.empty_like(x)
        if not xflat.is_contiguous():
            xflat = xflat.contiguous()
        yflat = torch.empty_like(xflat)
        if total <= 4194304:
            _floor_silu_tile_kernel[(triton.cdiv(total, 256),)](
                xflat, yflat, BLOCK_SIZE=256)
        else:
            NUM_PROGS = triton.cdiv(total, 256)
            _floor_silu_loop_kernel[(NUM_PROGS,)](
                xflat, yflat, NUM_PROGS, BLOCK_SIZE=256)
        return yflat.reshape(x.shape)


Model = ModelNew
