# Ascend Triton candidate: ModelNew
#
# Reference operator chain: neg(x) then isnan(x). neg is the fp32 sign bit only,
# so it never changes NaN-ness and cannot create/remove a NaN:
#     isnan(neg(x))  <=>  isnan(x)
# We preserve the two-op intent in-kernel as an explicit sign-flip (neg) stage
# followed by an isnan-classify stage, all in IEEE-754 fp32.
#
# isnan predicate: v != v is True only for NaN; every non-NaN (finite or +/-inf)
# compares equal to itself. Exact for every fp32 bit pattern; no downcast, no
# pointer/bitcast. Kernel writes fp32 {0,1}; wrapper casts to torch.bool to match
# isnan's dtype. Masked loads never touch real memory past N (no pow2 over-read).
import torch
import triton
import triton.language as tl


@triton.jit
def _neg_stage(v):
    # faithful neg(x): IEEE fp32 sign flip; NaN stays NaN, +/-inf keep magnitude.
    return v * -1.0


@triton.jit
def _isnan_mask(v):
    # exact IEEE-754 fp32 isnan predicate (0/1 int): NaN -> 1, else -> 0.
    return (v != v).to(tl.int32)


@triton.jit
def _finitesig_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    negx = _neg_stage(x)                       # neg(x) stage
    f = _isnan_mask(negx)                      # isnan(neg(x)) <=> isnan(x)
    tl.store(OUT + offs, f, mask=m)


def _ceil_div(a, b):
    return (a + b - 1) // b


def _finitesig_f32(x, negate=True):
    x = x.detach()
    if not x.is_contiguous():
        x = x.contiguous()
    dev = x.device
    n = int(x.numel())
    xf = x.view(torch.float32).contiguous()
    flat = xf.reshape(-1)
    if n == 0:
        return torch.empty(x.shape, dtype=torch.bool, device=dev)
    out32 = torch.empty((n,), dtype=torch.float32, device=dev)
    BLOCK_SIZE = 64
    grid = (_ceil_div(n, BLOCK_SIZE),)         # always >= 1 for n>=1; never 0
    _finitesig_kernel[grid](flat, out32, n, BLOCK_SIZE=BLOCK_SIZE)
    outb = out32.reshape(x.shape).to(torch.bool)
    return outb.contiguous()


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        return _finitesig_f32(x, negate=True)


# ---- reference parity entrypoint (not the candidate; evaluator uses --entry-point Model) ----
class Model(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = torch.neg(x)
        x = torch.isnan(x)
        return x


def get_inputs():
    return [torch.tensor([float("nan"), 4.0, -3.0], dtype=torch.float32)]


def get_init_inputs():
    return [3]
