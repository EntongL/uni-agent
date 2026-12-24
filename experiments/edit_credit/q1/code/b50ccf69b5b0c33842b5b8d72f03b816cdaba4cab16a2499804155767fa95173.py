import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator:
#   x = softmax(x, dim=1)
#   x = F.one_hot(x.argmax(dim=1), num_classes=num_classes)
# softmax is monotonic over a row, so argmax(softmax(x)) == argmax(x).
# Output: int64 one-hot tensor of shape [batch_size, num_classes].


@triton.jit
def _softmax_argmax_one_hot_kernel(
    x_ptr,          # *fp32 input [M, NC]
    out_ptr,        # *i64 one-hot output [M, NC]
    NC,             # num_classes (row length), contiguous inner dim
    BLOCK_NC: tl.constexpr,
):
    row = tl.program_id(0)
    base_in = x_ptr + row * NC
    base_out = out_ptr + row * NC

    offs = tl.arange(0, BLOCK_NC)
    mask = offs < NC

    # load the raw row; softmax is monotonic so argmax on raw == argmax on softmax
    vals = tl.load(base_in + offs, mask=mask, other=float("-inf"))

    # numerical-safe argmax via softmax-free max; tie-break on smallest index
    mx = tl.max(vals, 0)
    # element equal to running max; first occurrence wins via cummax trick below
    eq = (vals == mx)
    # running inclusive OR of eq from left; first True position is argmax
    # We compute the index of the FIRST element that attains the max.
    idx_first = tl.min(tl.where(eq, offs, BLOCK_NC - 1), 0)

    onehot = (offs == idx_first).to(tl.int64)
    tl.store(base_out + offs, onehot, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, dim):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim

    def forward(self, x):
        NC = self.num_classes
        dev = x.device
        x2 = x.contiguous()
        M = x2.numel() // NC
        out = torch.empty((M, NC), device=dev, dtype=torch.int64)

        BLOCK_NC = triton.next_power_of_2(NC)
        _softmax_argmax_one_hot_kernel[(M,)](
            x2, out, NC, BLOCK_NC=BLOCK_NC
        )
        return out
