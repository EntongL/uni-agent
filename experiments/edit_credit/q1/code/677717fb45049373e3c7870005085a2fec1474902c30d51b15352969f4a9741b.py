import torch
import triton
import triton.language as tl


@triton.jit
def _lnot_fmod_tile(XPtr, OPtr, n_elem, MOD_SCALAR, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0).to(tl.int64) * BLOCK_SIZE
    idx_vec = block_start + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    in_bounds = idx_vec < n_elem.to(tl.int64)

    src_bit = tl.load(XPtr + idx_vec, mask=in_bounds, other=0).to(tl.int32)
    neg_gate = tl.where(src_bit == 0, 1, 0)
    pos_f32 = neg_gate.to(tl.float32)

    quo = tl.fdiv(pos_f32, MOD_SCALAR)
    quo_trunc = tl.math.trunc(quo)
    rem_f32 = pos_f32 - quo_trunc.to(tl.float32) * MOD_SCALAR

    tl.store(OPtr + idx_vec, rem_f32, mask=in_bounds)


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
        _lnot_fmod_tile[(triton.cdiv(total, BLK),)](
            xc, out_flat, total, self._mod_value, BLOCK_SIZE=BLK
        )
        return out_flat.view(x.shape)
