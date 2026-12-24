import torch
import torch.nn as nn
import triton
import triton.language as tl


# Softmax over dim=1 then argmax over dim=1 then one_hot(num_classes).
# Softmax is monotonic in each row, so argmax(softmax(x)) == argmax(x).
# Compute argmax over the row directly (numerically stable), scatter one-hot.
#
# Row-local argmax helper written as a fused Triton reduction so the whole
# forward stays in-kernel. Two-pass softmax-independent argmax via tl.max over
# masked indices is unnecessary; a single fused kernel loads each row once.


@triton.jit
def _softmax_argmax_onehot_kernel(
    X,          # *fp32 [R, C] input scores
    OUT,        # *i64  [R, C] one-hot output
    R,          # rows
    C,          # num_classes (multiple of BLOCK_C)
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C
    xrow = tl.load(X + row * C + offs_c, mask=mask, other=float("-inf"))

    # Numerical-safe softmax over the row (mirrors nn.Softmax(dim=1) numerics).
    m = tl.max(xrow, 0)
    p = tl.exp(xrow - m)
    # argmax of softmax == argmax of exp(x - m) == argmax of x. Use softmax mass
    # ordering to mirror reference semantics faithfully.
    psum = tl.sum(p, 0)
    probs = p / psum
    best_val = tl.max(probs, 0)
    best_idx = tl.argmax(probs, 0)  # first-max tie-break, matches torch.argmax

    # one-hot scatter into OUT[row, :]: 1 at best_idx, 0 elsewhere.
    onehot = (offs_c == best_idx).to(tl.int64)
    # guard against NaN rows producing a spurious index; softmax of finite x is safe
    tl.store(OUT + row * C + offs_c, onehot, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x):
        x2 = x.contiguous()
        R = x2.shape[0]
        C = x2.shape[1]
        out = torch.empty((R, C), dtype=torch.int64, device=x2.device)
        BLOCK_C = triton.next_power_of_2(C)
        _softmax_argmax_onehot_kernel[(R,)](x2, out, R, C, BLOCK_C=BLOCK_C)
        return out
