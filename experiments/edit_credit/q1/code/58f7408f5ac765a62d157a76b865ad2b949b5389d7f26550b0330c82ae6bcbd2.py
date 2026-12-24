import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    x_ptr, out_ptr,
    B, C, H, W, OH, OW,
    BC_BLOCK: tl.constexpr,
    WW_TILE: tl.constexpr,
):
    pid_m = tl.program_id(0)      # over OH * OW
    pid_bc = tl.program_id(1)     # over ceil(BC / BC_BLOCK)

    oh = pid_m // OW
    ow = pid_m % OW

    # adaptive avg pool input window for output (oh, ow)
    # h_start = floor(oh * H / OH), h_end = ceil((oh+1) * H / OH)
    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H + OH - 1) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W + OW - 1) // OW

    hwin = h_end - h_start
    wwin = w_end - w_start

    bc0 = pid_bc * BC_BLOCK
    bc_off = bc0 + tl.arange(0, BC_BLOCK)
    bc_mask = bc_off < (B * C)

    # decompose bc -> (b, c) for indexing x[b, c, h, w]
    b_idx = bc_off // C
    c_idx = bc_off % C

    # x base pointer offset for (b, c, 0, 0): (b*C + c) * H * W
    bc_base = (b_idx.to(tl.int64) * C + c_idx.to(tl.int64)) * (H * W)

    acc = tl.zeros((BC_BLOCK,), dtype=x_ptr.dtype.element_ty)

    w_arange = tl.arange(0, WW_TILE)
    wmask = w_arange < wwin
    # loop over input rows in the vertical window
    for hh in tl.range(0, hwin):
        h_abs = h_start + hh
        # pointer for x[b, c, h_abs, w_start + w_arange]
        ptrs = x_ptr + bc_base[:, None] + (h_abs * W) + (w_start + w_arange)[None, :]
        mask2 = bc_mask[:, None] & wmask[None, :]
        vals = tl.load(ptrs, mask=mask2, other=0.0)
        row_sum = tl.sum(vals, axis=1)
        acc += row_sum

    cnt = (hwin * wwin).to(x_ptr.dtype.element_ty)
    mean = acc / cnt
    mean = tl.maximum(mean, tl.zeros_like(mean))  # relu

    # output index: out[b, c, oh, ow]; (b*C + c) * OH*OW + oh*OW + ow
    out_bc_base = (b_idx.to(tl.int64) * C + c_idx.to(tl.int64)) * (OH * OW) + (oh * OW + ow)
    optrs = out_ptr + out_bc_base
    tl.store(optrs, mean, mask=bc_mask)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh = int(output_size[0])
            self.ow = int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = int(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        OH = self.oh
        OW = self.ow
        BC = B * C

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)

        # horizontal window width (uniform here); constexpr vector tile = pow2 >= it
        wwin_max = (W + OW - 1) // OW
        WW_TILE = triton.next_power_of_2(wwin_max)
        if WW_TILE < 8:
            WW_TILE = 8

        BC_BLOCK = 32
        num_bc_blocks = triton.cdiv(BC, BC_BLOCK)

        grid = (OH * OW, num_bc_blocks)
        _adaptive_avgpool2d_relu_kernel[grid](
            x, out,
            B, C, H, W, OH, OW,
            BC_BLOCK=BC_BLOCK,
            WW_TILE=WW_TILE,
        )
        return out
