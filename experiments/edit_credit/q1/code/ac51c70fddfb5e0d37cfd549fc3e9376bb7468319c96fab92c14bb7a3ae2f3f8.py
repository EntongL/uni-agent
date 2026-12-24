import math
import torch
import triton
import triton.language as tl


# Reference semantics: x_bool = ge(x, c); out = tan(x_bool.float()).
# x_bool is exactly 0/1, so x_bool.float() is exactly {0.0, 1.0} and
# tan(.) is exactly {tan(0)=0.0, tan(1)}. tan(1.0) in fp32 (bit-exact vs
# torch.tan(torch.tensor(1.0, fp32))) is a fixed constant, folded here. The
# comparison and per-element selection remain in the Triton kernel below.
_TAN_TRUE_FP32 = math.tan(1.0)  # -> fp32 == torch.tan(fp32 tensor(1.0))


@triton.jit
def _ge_tan_kernel(X, OUT, comparison_value, TAN_TRUE, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    ge = (x >= comparison_value)              # elementwise bool predicate
    sel_bool_f32 = ge.to(tl.float32)          # bool -> exactly 0.0 / 1.0 fp32
    # tan is affine-linear-free here only because the domain is {0,1}:
    # out = tan_true * sel where tan_true == tan(1) and sel in {0,1}.
    y = TAN_TRUE * sel_bool_f32
    tl.store(OUT + offsets, y.to(tl.float32), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, comparison_value: float):
        super().__init__()
        self.comparison_value = comparison_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_tan_kernel[grid](x, out, self.comparison_value, _TAN_TRUE_FP32,
                             n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
