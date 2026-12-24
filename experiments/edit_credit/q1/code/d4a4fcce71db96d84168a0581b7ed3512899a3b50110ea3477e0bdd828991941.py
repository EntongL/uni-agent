import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _op_kernel(X, W1, B1, W2, B2, OUT,
               IN_SIZE: tl.constexpr, HID: tl.constexpr, NUM_CLASSES: tl.constexpr,
               HID_BLK: tl.constexpr, X_BLK: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, HID_BLK)
    km = k < HID
    acc_y = tl.zeros((HID_BLK,), dtype=tl.float32)
    for j0 in range(0, IN_SIZE, X_BLK):
        j = j0 + tl.arange(0, X_BLK)
        jm = j < IN_SIZE
        xv = tl.load(X + row * IN_SIZE + j, mask=jm, other=0.0)
        w1 = tl.load(W1 + k[:, None] * IN_SIZE + j[None, :],
                     mask=km[:, None] & jm[None, :], other=0.0)
        acc_y += tl.sum(w1 * xv[None, :], axis=1)
    y = tl.maximum(acc_y + tl.load(B1 + k, mask=km, other=0.0), 0.0)
    ys = tl.where(km, y, -1e9)
    e = tl.exp(ys - tl.max(ys, axis=0))
    e = e / tl.sum(e, axis=0)
    z = tl.minimum(e, 1.0)
    c = tl.arange(0, NUM_CLASSES)
    w2 = tl.load(W2 + c[:, None] * HID + k[None, :], mask=km[None, :], other=0.0)
    res = tl.sum(w2 * z[None, :], axis=1) + tl.load(B2 + c)
    tl.store(OUT + row * NUM_CLASSES + c, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self._input_size = input_size
        self._hidden_size = hidden_size
        self._num_classes = num_classes
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
        self.hardtanh = nn.Hardtanh()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        inp, hid, nc = self._input_size, self._hidden_size, self._num_classes
        dev = x.device
        M = x.shape[0]
        w1cm = torch.as_strided(self.fc1.weight, (inp, hid), (1, inp))
        w2cm = torch.as_strided(self.fc2.weight, (hid, nc), (1, hid))
        O = torch.empty(M, nc, device=dev, dtype=torch.float32)
        _op_kernel[(M,)](x, w1cm, self.fc1.bias, w2cm, self.fc2.bias, O,
                         IN_SIZE=inp, HID=hid, NUM_CLASSES=nc, HID_BLK=512, X_BLK=128)
        return O[:, :10]
