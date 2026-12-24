import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_exp_kernel(xf_ptr, out_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    # xf_ptr: float32 view of complex64 storage, length 2*n_elem, layout [re0,im0,re1,im1,...]
    # Fixed grid of programs; each program strides over tiles by num_programs(0).
    start_pid = tl.program_id(0)
    step = tl.num_programs(0)
    for tile in tl.range(start_pid, tl.cdiv(n_elem, BLOCK_SIZE), step):
        offs = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        zr = tl.load(xf_ptr + 2 * offs, mask=mask, other=0.0)
        zi = tl.load(xf_ptr + 2 * offs + 1, mask=mask, other=0.0)
        mag = tl.sqrt(zr * zr + zi * zi)
        res = tl.exp(mag)
        tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is complex64. abs->exp of the complex magnitude yields a real float32 output.
        # Reinterpret complex64 storage as interleaved float32 pairs; the operator math
        # (magnitude then exp) is computed entirely inside the Triton kernel.
        orig_shape = x.shape
        xflat = x.reshape(-1)
        n_elem = xflat.numel()
        xf = xflat.view(torch.float32)  # length 2*n_elem, [re,im,...]
        out = torch.empty((n_elem,), dtype=torch.float32, device=x.device)

        if n_elem == 0:
            return out.reshape(orig_shape)

        BLOCK_SIZE = 128
        # Fixed program count, capped to a safe launch bound without min() on the grid.
        nprog = 256
        if nprog > 65535:
            nprog = 65535
        _abs_exp_kernel[(nprog,)](xf, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
