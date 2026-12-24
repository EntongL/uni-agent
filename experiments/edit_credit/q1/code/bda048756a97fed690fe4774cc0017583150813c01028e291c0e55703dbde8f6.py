import torch
import triton
import triton.language as tl

# torch.float32 tan(1.0) evaluated exactly on this runtime. fv below is only ever
# 0.0 or 1.0 (from the ge comparison cast to float), so fv * TAN_ONE reproduces
# tan(fv) bit-for-bit: 0*TAN_ONE == 0.0 and 1*TAN_ONE == TAN_ONE == torch.tan(1.0).
_TAN_ONE_F32 = float(torch.tan(torch.as_tensor([1.0], dtype=torch.float32))[0])


@triton.jit
def _ge_tan_kernel(X, OUT, comparison_value, TAN_ONE_F32, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    ge_res = x >= comparison_value
    fv = ge_res.to(tl.float32)          # True->1.0, False->0.0
    res = fv * TAN_ONE_F32              # == tan(fv) exactly for fv in {0,1}
    tl.store(OUT + block_offset, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, comparison_value: float):
        super().__init__()
        self.comparison_value = comparison_value
        self._tan_one_f32 = _TAN_ONE_F32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_tan_kernel[grid](x, out, self.comparison_value, self._tan_one_f32, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
