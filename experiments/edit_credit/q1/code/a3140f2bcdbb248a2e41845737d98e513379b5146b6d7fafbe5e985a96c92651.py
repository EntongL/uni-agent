import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_kernel(X, Out,
                    NUM_ROWS, NUM_CLASSES,
                    BLOCK_ROWS: tl.constexpr, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    offs_r = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    offs_c = tl.arange(0, BLOCK_C)

    mrow = offs_r < NUM_ROWS
    mcol = offs_c < NUM_CLASSES

    # x is treated as flat reshaped values (reshape preserves row-major order);
    # one_hot appends NUM_CLASSES as the innermost dim so
    # flat_out = row * NUM_CLASSES + col.
    xv = tl.load(X + offs_r, mask=mrow, other=0).to(tl.int64)

    xv2 = tl.broadcast_to(xv[:, None], (BLOCK_ROWS, 1))
    cv2 = tl.broadcast_to(offs_c[None, :], (1, BLOCK_C)).to(tl.int64)

    hit = (xv2 == cv2) & mrow[:, None] & mcol[None, :]
    val = tl.where(hit, 1, 0).to(tl.int64)

    out_offs = offs_r[:, None].to(tl.int64) * NUM_CLASSES + offs_c[None, :].to(tl.int64)
    mask2d = mrow[:, None] & mcol[None, :]
    tl.store(Out + out_offs, val, mask=mask2d)


def _npow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, input_shape, num_classes):
        super(ModelNew, self).__init__()
        self.input_shape = tuple(int(s) for s in input_shape)
        self.num_classes = int(num_classes)

    def forward(self, x):
        xf = x.reshape(-1)                    # reshape(): row-major view semantics preserved
        dev = xf.device
        n_rows = int(xf.numel())
        nc = self.num_classes

        out2d = torch.empty((n_rows, nc), device=dev, dtype=torch.int64)

        BLOCK_C = _npow2(nc)                  # power-of-2 >= nc (>=1), no min()/max() clamp
        BLOCK_ROWS = 16
        NUM_PROG = (n_rows + BLOCK_ROWS - 1) // BLOCK_ROWS

        _one_hot_kernel[(NUM_PROG,)](
            xf, out2d,
            n_rows, nc,
            BLOCK_ROWS=BLOCK_ROWS, BLOCK_C=BLOCK_C,
        )

        # Reinterpret flat (n_rows, nc) back to input_shape + (nc,) row-major.
        return out2d.view(self.input_shape + (nc,))
