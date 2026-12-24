import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_linear_glu(Xptr, Wptr, Bptr, Op, M, IN,
                    BLOCK_IN: tl.constexpr):
    # Each program handles one row
    row = tl.program_id(0)
    if row < M:
        # load x row: [BLOCK_IN]
        cols = tl.arange(0, BLOCK_IN)
        xv = tl.load(Xptr + row * IN + cols)
        xs = tl.sin(xv)
        # compute y = xs @ W.T + B
        # W is [IN, IN], W.T is [IN, IN]
        # y[i] = sum_j xs[j] * W[i, j] + B[i]
        # We need y[0:HALF] and y[HALF:IN]
        half = BLOCK_IN // 2
        oc = tl.arange(0, half)
        # first half: y[i] for i in [0, half)
        wf_row = tl.load(Wptr + oc * IN + cols)  # [half, BLOCK_IN] = W[0:half, :]
        bf = tl.load(Bptr + oc)
        yf = tl.sum(xs[None, :] * wf_row, axis=1) + bf  # [half]
        # second half: y[i] for i in [half, IN)
        ws_row = tl.load(Wptr + (half + oc) * IN + cols)  # [half, BLOCK_IN] = W[half:IN, :]
        bs = tl.load(Bptr + half + oc)
        ys = tl.sum(xs[None, :] * ws_row, axis=1) + bs  # [half]
        result = yf * tl.sigmoid(ys)
        tl.store(Op + row * half + oc, result)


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
                              BLOCK_IN=IN, num_warps=4)
        return out
