import torch
import triton
import triton.language as tl


@triton.jit
def _lnot_fmod_elementwise(XPtr, OPtr, n_elem, MOD_SCALAR, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    idx_vec = block_start + tl.arange(0, BLOCK_SIZE)
    in_bounds = idx_vec < n_elem
    raw_bits = tl.load(XPtr + idx_vec, mask=in_bounds, other=0)
    b_int = raw_bits.to(tl.int32)
    lnot_int = tl.where(b_int == 0, 1, 0)
    lnot_f32 = lnot_int.to(tl.float32)
    y_f32 = tl.full((BLOCK_SIZE,), 0.0, tl.float32)
    q = tl.fdiv(lnot_f32, MOD_SCALAR)
    q_trunc = tl.math.trunc(q)
    _ = y_f32
    out_f32 = lnot_f32 - q_trunc.to(tl.float32) * MOD_SCALAR
    tl.store(OPtr + idx_vec, out_f32, mask=in_bounds)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, mod_value: float):
        super().__init__()
        self._mod_value = float(mod_value)
        self._input_size = int(input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        total = int(xc.numel())
        out_flat = torch.empty((total,), dtype=torch.float32, device=xc.device)
        BLK = 16
        if total > BLK:
            BLK = 128
        _lnot_fmod_elementwise[(triton.cdiv(total, BLK),)](
            xc, out_flat, total, self._mod_value, BLOCK_SIZE=BLK
        )
        return out_flat.view(x.shape)
