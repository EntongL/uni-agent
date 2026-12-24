import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool_relu_vec(
    X_ptr, OUT_ptr,
    N, C, H_in, W_in, OH_in, OW_in,
    TILE_W: tl.constexpr,
):
    # Each program handles one (n, c, oh) and a tile of ow outputs.
    pid = tl.program_id(0)
    C_OH = C * OH_in
    nc = pid // OH_in
    oh = pid % OH_in
    n = nc // C
    c = nc % C

    hs = (oh * H_in) // OH_in
    he = ((oh + 1) * H_in) // OH_in
    cnt_h = he - hs

    ow0 = tl.program_id(1) * TILE_W
    ow_off = ow0 + tl.arange(0, TILE_W)
    ow_mask = ow_off < OW_in

    # per-ow window start/end in input W
    ws = (ow_off * W_in) // OW_in
    we = ((ow_off + 1) * W_in) // OW_in
    cnt_w = we - ws

    base_nc = (n * C + c) * (H_in * W_in)

    # accumulate over dh rows; for each row gather a 2D tile [TILE_W, BW]
    # We loop dw in chunks. Simpler: loop over dh and dw both with scalar-free vectorization.
    # Use acc shape [TILE_W], loop dh (scalar) and inner dw via vector load of width cnt_w? cnt_w varies per ow.
    # To keep uniform, loop dw scalar over max and mask.
    max_cw = tl.max(cnt_w)
    acc = tl.zeros((TILE_W,), dtype=X_ptr.dtype.element_ty)
    for dh in tl.range(0, cnt_h):
        row_base = base_nc + (hs + dh) * W_in
        for dw in tl.range(0, max_cw):
            col = ws + dw
            valid = (dw < cnt_w) & ow_mask
            v = tl.load(X_ptr + row_base + col, mask=valid, other=0.0)
            acc += v

    cnt = (cnt_h * cnt_w).to(X_ptr.dtype.element_ty)
    avg = acc / cnt
    res = tl.maximum(avg, tl.zeros((TILE_W,), dtype=X_ptr.dtype.element_ty))

    obase = ((n * C + c) * OH_in) * OW_in + oh * OW_in
    tl.store(OUT_ptr + obase + ow_off, res, mask=ow_mask)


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
        N, C, H_in, W_in = x.shape
        OH_in = self.oh
        OW_in = self.ow

        out = torch.empty((N, C, OH_in, OW_in), dtype=x.dtype, device=x.device)

        TILE_W = 16
        nw_tiles = triton.cdiv(OW_in, TILE_W)
        grid = (N * C * OH_in, nw_tiles)
        _adaptive_avgpool_relu_vec[grid](
            x, out,
            N, C, H_in, W_in, OH_in, OW_in,
            TILE_W=TILE_W,
        )
        return out
