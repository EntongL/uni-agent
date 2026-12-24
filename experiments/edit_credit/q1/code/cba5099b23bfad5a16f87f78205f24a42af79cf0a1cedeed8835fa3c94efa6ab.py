import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_glu(Xptr, Wptr, Bptr, Op, M, IN,
                    BLOCK_IN: tl.constexpr, HALF: tl.constexpr):
    row = tl.program_id(0)
    if row < M:
        cols = tl.arange(0, BLOCK_IN)
        xv = tl.load(Xptr + row * IN + cols)
        xs = tl.sin(xv)
        oc = tl.arange(0, HALF)
        wf_row = tl.load(Wptr + oc * IN + cols)
        bf = tl.load(Bptr + oc)
        yf = tl.sum(xs[None, :] * wf_row, axis=1) + bf
        ws_row = tl.load(Wptr + (HALF + oc) * IN + cols)
        bs = tl.load(Bptr + HALF + oc)
        ys = tl.sum(xs[None, :] * ws_row, axis=1) + bs
        result = yf * tl.sigmoid(ys)
        tl.store(Op + row * HALF + oc, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        inp = x
        half = self.in_features // 2
        out_shape = (inp.shape[0], half)
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        M, IN = inp.shape
        grid = (M,)
        _sin_linear_glu[grid](inp, self.dense.weight, self.dense.bias, out, M, IN,
                              BLOCK_IN=IN, HALF=half, num_warps=4)
        return out
