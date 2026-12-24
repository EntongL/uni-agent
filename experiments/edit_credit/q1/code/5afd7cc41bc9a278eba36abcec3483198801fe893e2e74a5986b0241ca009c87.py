import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_sigmoid_fc_kernel(
    x_ptr,
    w1_ptr, b1_ptr,
    w2_ptr, b2_ptr,
    out_ptr,
    N,
    IN: tl.constexpr,
    HID: tl.constexpr,
    OUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    n_off = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_off < N

    in_off = tl.arange(0, IN)
    hid_off = tl.arange(0, HID)
    out_off = tl.arange(0, OUT)

    # x: [N, IN]
    x = tl.load(x_ptr + n_off[:, None] * IN + in_off[None, :],
                mask=n_mask[:, None], other=0.0)
    # NaN check: NaN is the only value not equal to itself
    isnan_mask = (x != x)
    a = tl.sigmoid(isnan_mask.to(tl.float32)).to(tl.float64)  # [N, IN]

    # fc1: W1 [HID, IN], b1 [HID]  -> h = a @ W1^T + b1  (explicit, float64)
    w1 = tl.load(w1_ptr + hid_off[:, None] * IN + in_off[None, :]).to(tl.float64)  # [HID, IN]
    b1 = tl.load(b1_ptr + hid_off).to(tl.float64)
    h = tl.sum(a[:, None, :] * w1[None, :, :], axis=2) + b1[None, :]  # [N, HID]
    h = tl.sigmoid(h.to(tl.float32)).to(tl.float64)

    # fc2: W2 [OUT, HID], b2 [OUT]  -> out = h @ W2^T + b2
    w2 = tl.load(w2_ptr + out_off[:, None] * HID + hid_off[None, :]).to(tl.float64)  # [OUT, HID]
    b2 = tl.load(b2_ptr + out_off).to(tl.float64)
    o = tl.sum(h[:, None, :] * w2[None, :, :], axis=2) + b2[None, :]  # [N, OUT]

    tl.store(out_ptr + n_off[:, None] * OUT + out_off[None, :], o.to(out_ptr.dtype.element_ty),
             mask=n_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        N = x.shape[0]
        IN = self.input_size
        HID = self.hidden_size
        OUT = self.output_size
        dev = x.device
        out = torch.empty((N, OUT), device=dev, dtype=x.dtype)
        BLOCK_N = 16
        grid = (triton.cdiv(N, BLOCK_N),)
        _isnan_sigmoid_fc_kernel[grid](
            x,
            self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias,
            out,
            N,
            IN=IN, HID=HID, OUT=OUT,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
