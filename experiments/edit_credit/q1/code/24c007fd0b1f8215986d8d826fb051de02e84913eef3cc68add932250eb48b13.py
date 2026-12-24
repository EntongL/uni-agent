import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, W, Wout,
    CIN, COUT, K, S, D, PAD,
    BLK_OUT: tl.constexpr,
    BLK_W: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_o = tl.program_id(1)
    pid_w = tl.program_id(2)

    # Raw out-channel / width index vectors; masks drive all bounds handling.
    oc = pid_o * BLK_OUT + tl.arange(0, BLK_OUT)
    wi = pid_w * BLK_W + tl.arange(0, BLK_W)
    oc_ok = oc < COUT
    wi_ok = wi < Wout

    # Clean in-bounds indices for every load; real (oc, wi) recovered on store.
    oc_safe = tl.where(oc_ok, oc, 0)
    wi_safe = tl.where(wi_ok, wi, 0)

    x_ptr = x_ptr + pid_n * CIN * W
    y_ptr = y_ptr + pid_n * COUT * Wout

    acc = tl.zeros((BLK_OUT, BLK_W), dtype=x_ptr.dtype.element_ty)
    # Iterate over every (in_channel, tap) pair with a scalar while-loop so the
    # loop count stays dynamic (K and CIN are runtime values).  All per-lane
    # arithmetic uses the loop scalar, which is uniform across lanes.
    total = CIN * K
    it = 0
    while it < total:
        i = it // K
        k = it - i * K
        # xin is a 1D (BLK_W,) vector of source positions for this tap.
        xin = wi_safe * S - PAD + D * k
        xin_ok = (xin >= 0) & (xin < W)
        xin_s = tl.where(xin_ok, xin, 0)
        xs = tl.load(x_ptr + i * W + xin_s)               # (BLK_W,)
        xs = tl.where(xin_ok, xs, 0.0)                    # zero padded positions
        ws = tl.load(w_ptr + (oc_safe * CIN + i) * K + k)  # (BLK_OUT,)
        ws = tl.where(oc_ok, ws, 0.0)
        acc += ws[:, None] * xs[None, :]
        it += 1

    bias = tl.load(b_ptr + oc_safe)
    bias = tl.where(oc_ok, bias, 0.0)
    acc += bias[:, None]

    occ2 = oc_safe[:, None]
    woi2 = wi_safe[None, :]
    out_mask = (oc_ok[:, None]) & (wi_ok[None, :])
    acc = tl.where(out_mask, acc, 0.0)
    tl.store(y_ptr + occ2 * Wout + woi2, acc)


def _as_int(v):
    if isinstance(v, (tuple, list)):
        v = v[0]
    if isinstance(v, torch.Tensor):
        v = int(v.item())
    return int(v)


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        in_channels = args[0] if len(args) > 0 else kwargs["in_channels"]
        out_channels = args[1] if len(args) > 1 else kwargs["out_channels"]
        kernel_size = args[2] if len(args) > 2 else kwargs["kernel_size"]
        stride = args[3] if len(args) > 3 else kwargs.get("stride", 1)
        padding = args[4] if len(args) > 4 else kwargs.get("padding", 0)
        dilation = args[5] if len(args) > 5 else kwargs.get("dilation", 1)
        bias = args[6] if len(args) > 6 else kwargs.get("bias", True)

        self._in_channels = in_channels
        self._out_channels = out_channels
        self._kernel_size = kernel_size
        self._stride = stride
        self._padding = padding
        self._dilation = dilation
        self._bias = bias

        cin = _as_int(in_channels)
        cout = _as_int(out_channels)
        ks = _as_int(kernel_size)
        dil = _as_int(dilation)

        # Conv1d parameter shapes: weight[out, in, k], bias[out].
        self.weight = nn.Parameter(torch.empty(cout, cin, ks))
        if bias:
            self.bias = nn.Parameter(torch.empty(cout))
        else:
            self.register_parameter("bias", None)

        # Deterministic replica of nn.Conv1d parameter init (Kaiming uniform).
        with torch.no_grad():
            fan_in = cin * ks * dil
            bound = (1.0 / fan_in) ** 0.5
            self.weight.uniform_(-bound, bound)
            if bias:
                self.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cin = _as_int(self._in_channels)
        cout = _as_int(self._out_channels)
        ks = _as_int(self._kernel_size)
        st = _as_int(self._stride)
        dil = _as_int(self._dilation)
        pad = _as_int(self._padding)

        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        B = x.shape[0]
        W = x.shape[2]
        Wout = (W + 2 * pad - dil * (ks - 1) - 1) // st + 1

        y = torch.empty((B, cout, Wout), device=x.device, dtype=x.dtype)
        w = self.weight
        b = self.bias if self.bias is not None else torch.zeros(
            cout, device=x.device, dtype=x.dtype)

        BLK_OUT = triton.next_power_of_2(cout)
        BLK_W = 32
        grid = (B, triton.cdiv(cout, BLK_OUT), triton.cdiv(Wout, BLK_W))
        _conv1d_kernel[grid](
            x, w, b, y, B, W, Wout, cin, cout, ks, st, dil, pad,
            BLK_OUT=BLK_OUT, BLK_W=BLK_W,
        )

        if squeeze:
            return y.squeeze(0)
        return y


if __name__ == "__main__":
    torch.manual_seed(0)
    cin, cout, ks, W = 1, 64, 3, 256
    x = torch.randn(16, cin, W)
    w = torch.randn(cout, cin, ks)
    b = torch.randn(cout)
    ref = torch.nn.functional.conv1d(x, w, b)
    m = ModelNew(cin, cout, ks)
    m.weight = nn.Parameter(w)
    m.bias = nn.Parameter(b)
    out = m(x)
    print("max abs err vs F.conv1d:", (out - ref).abs().max().item())
