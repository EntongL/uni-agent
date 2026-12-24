import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference semantics (reference.py):
#   x = torch.isneginf(x)          # bool tensor, True where x == -inf
#   x = nn.Sigmoid()(x)            # bool promoted to float {0.0, 1.0} then sigmoid
# => out[i] = sigmoid(1.0) if x[i] == -inf else sigmoid(0.0); result dtype float32.
#
# This Ascend/AclLL Triton build does not expose tl.isinf, so -inf is detected by an
# exact ordered float equality against a -inf constexpr immediate (canonical torch
# isneginf semantics for IEEE floats): True only for the value -inf, False for finite,
# +inf and NaN. Triton promotes the scalar to the loaded tensor's float type for the
# comparison, and -inf is exactly representable in every IEEE width, so this is exact.

_NEG_INF_CK = tl.constexpr(float("-inf"))


@triton.jit
def _isneginf_sigmoid_elemwise_in_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = block_offsets < n_elements

    xi = tl.load(x_ptr + block_offsets, mask=mask)
    # torch.isneginf(xi): True iff xi is exactly negative infinity.
    is_neg_inf = (xi == _NEG_INF_CK)
    # emulate PyTorch bool -> float promotion then sigmoid(y), y in {0.0, 1.0}.
    y = is_neg_inf.to(tl.float32)
    out = tl.sigmoid(y)
    tl.store(out_ptr + block_offsets, out, mask=mask)


def _launch_isneginf_sigmoid(x: torch.Tensor):
    """Run the fused isneginf -> (bool->float) -> sigmoid elementwise kernel."""
    x_flat = x.reshape(-1)
    if not x_flat.is_contiguous():
        x_flat = x_flat.contiguous()
    out_flat = torch.empty(x_flat.shape, dtype=torch.float32, device=x.device)
    n = x_flat.numel()
    BLOCK_SIZE = 512
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _isneginf_sigmoid_elemwise_in_kernel[grid](x_flat, out_flat, n, BLOCK_SIZE=BLOCK_SIZE)
    return out_flat


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        base_shape = x.shape
        result_flat = _launch_isneginf_sigmoid(x)
        return result_flat.reshape(base_shape)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return []
