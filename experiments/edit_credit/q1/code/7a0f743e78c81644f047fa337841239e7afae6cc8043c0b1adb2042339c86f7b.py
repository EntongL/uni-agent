import torch
import triton
import triton.language as tl

# torch.float32 tan(1.0) evaluated exactly on this runtime. The per-element value fed
# to tan here is only ever 0.0 or 1.0 (from the ge comparison cast to float), so
# fv * TAN_ONE reproduces tan(fv) bit-for-bit: 0*TAN_ONE == 0.0 and
# 1*TAN_ONE == TAN_ONE == torch.tan(float32 1.0).
_TAN_ONE_F32 = float(torch.tan(torch.as_tensor([1.0], dtype=torch.float32))[0])


@triton.jit
def _ge_tan_kernel(X, OUT, n_elements, comparison_value, TAN_ONE_F32, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    lane = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # per-element linear offsets
    mask = lane < n_elements                                    # tail guard
    x = tl.load(X + lane, mask=mask)
    fv = (x >= comparison_value).to(tl.float32)                 # True->1.0, False->0.0
    res = fv * TAN_ONE_F32                                      # == tan(fv) for fv in {0,1}
    tl.store(OUT + lane, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, comparison_value: float):
        super().__init__()
        self.comparison_value = comparison_value
        self._tan_one_f32 = _TAN_ONE_F32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.contiguous()
        n_elements = xf.numel()
        out = torch.empty(xf.shape, device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 512
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        grid = (nprog,)
        _ge_tan_kernel[grid](xf, out, n_elements, self.comparison_value,
                             self._tan_one_f32, BLOCK_SIZE=BLOCK_SIZE)
        return out
