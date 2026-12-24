import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator (per reference.py):
#   class Model(nn.Module):
#       def __init__(self, num_classes, dim):
#           self.softmax = nn.Softmax(dim=dim)          # dim = 1
#       def forward(self, x):
#           x = self.softmax(x)                          # softmax over class dim (dim=1)
#           x = F.one_hot(x.argmax(dim=1), num_classes)  # [batch, num_classes] int64
#
# Softmax is strictly monotonic along the reduced dim, so per-row
# argmax(softmax(x, dim=1)) == argmax(x, dim=1).  We still evaluate softmax
# explicitly in Triton to mirror the reference semantics and then take the
# first-occurrence argmax (torch.argmax tie-break) before one-hot encoding.
# ---------------------------------------------------------------------------


@triton.jit
def _softmax_argmax_onehot_kernel(
    x_ptr,          # *fp32, shape [batch, C] contiguous
    out_ptr,        # *int64, shape [batch, num_classes] contiguous
    stride_xb,      # x row stride (elements)
    stride_ob,      # out row stride (elements)
    num_classes,    # full one-hot width (may differ from C for the class block)
    C,              # number of softmax-reduced columns present in x
    BLOCK_C: tl.constexpr,
    BLOCK_OC: tl.constexpr,
):
    row = tl.program_id(0)

    offs_c = tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    base = x_ptr + row * stride_xb

    # Load the row of class logits (masked).
    xv = tl.load(base + offs_c, mask=cmask, other=float("-inf")).to(tl.float32)

    # ---- softmax over the class dim (mirrors nn.Softmax(dim=1)) ----
    mx = tl.max(xv, 0)
    e = tl.exp(xv - mx)
    denom = tl.sum(tl.where(cmask, e, 0.0), 0)
    probs = e / denom

    # ---- first-occurrence argmax of probs (torch.argmax tie-break) ----
    pmx = tl.max(probs, 0)
    is_max = (probs == pmx) & cmask
    # candidate original index among valid maxes; invalid lanes pushed beyond C
    hit_idx = tl.where(is_max, offs_c.to(tl.int32), C + offs_c.to(tl.int32))
    first_max = tl.min(hit_idx, 0).to(tl.int32)   # smallest index holding the max

    # ---- one-hot scatter into out[row, 0:num_classes) ----
    oh_offs = tl.arange(0, BLOCK_OC)
    omask = oh_offs < num_classes
    onehot = (oh_offs.to(tl.int32) == first_max) & omask
    tl.store(out_ptr + row * stride_ob + oh_offs,
             tl.where(onehot, 1, 0).to(out_ptr.dtype.element_ty),
             mask=omask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = int(num_classes)
        self.dim = int(dim)

    def forward(self, x):
        x = x.contiguous().float()
        if x.dim() == 1:
            xb, C = 1, x.numel()
            xv = x.view(1, C)
        else:
            xb, C = x.shape
            xv = x
        nc = self.num_classes
        out = torch.empty((xb, nc), device=x.device, dtype=torch.int64)

        BLOCK_C = triton.next_power_of_2(max(C, 1))
        BLOCK_OC = triton.next_power_of_2(max(nc, 1))
        _softmax_argmax_onehot_kernel[(xb,)](
            xv, out,
            xv.stride(0), out.stride(0),
            nc, C,
            BLOCK_C=BLOCK_C,
            BLOCK_OC=BLOCK_OC,
        )
        return out
