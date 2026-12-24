import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_one_hot_kernel(X, Y,
                         num_classes, H, W,
                         C_BLOCK: tl.constexpr,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)

    hw = H * W
    c = tl.arange(0, C_BLOCK)
    hh = tl.arange(0, BLOCK_H)
    ww = tl.arange(0, BLOCK_W)

    # X is (num_classes, hw); each program reduces over c for its (h, w) pixel.
    # reduce mask: [C, HW] (c==k broadcast over C, h/w broadcast over HW)
    base = X + pid * num_classes + c[:, None] * hw
    offs = (hh * W + ww)[None, :]
    reduce_mask = (c[:, None] < num_classes) & ((hh[:, None] < H) & (ww[None, :] < W))

    acc = tl.full((BLOCK_H, BLOCK_W), -float("inf"), dtype=X.dtype.element_ty)
    # onehot mask: [C] scalar-per-channel, used to gather each class argmax
    onehot_mask = c < num_classes
    onehot = tl.zeros((C_BLOCK,), dtype=Y.dtype.element_ty)

    for k in range(0, num_classes):
        ptr = base + k * hw + offs
        x = tl.load(ptr, mask=reduce_mask, other=0.0)
        # tanh(x) = (e^{2x} - 1) / (e^{2x} + 1), stable via exp(min(0, 2x)); valid for +/-x
        t = 2.0 * x
        et = tl.exp(tl.minimum(t, 0.0))
        tanh_x = (et - 1.0) / (et + 1.0)
        is_new = (tanh_x > acc) & reduce_mask
        acc = tl.where(is_new, tanh_x, acc)
        arg = tl.sum(tl.where(is_new, k, 0))  # argmax class index for this pixel (scalar)
        onehot = tl.where((c == arg) & onehot_mask, 1, onehot)

    tl.store(Y + pid * num_classes + c, onehot, mask=onehot_mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, self.num_classes), dtype=x.dtype, device=x.device)
        C_BLOCK = triton.next_power_of_2(self.num_classes)
        _tanh_one_hot_kernel[(B,)](
            x, out,
            self.num_classes, H, W,
            C_BLOCK=C_BLOCK, BLOCK_H=16, BLOCK_W=16,
        )
        return out
