import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv1d_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
    W, Wout,
    CIN, COUT, K, S, D, PAD,
    BLK_OUT: tl.constexpr,
    BLK_W: tl.constexpr,
):
    pid_o = tl.program_id(0)
    pid_w = tl.program_id(1)

    oc = pid_o * BLK_OUT + tl.arange(0, BLK_OUT)
    w0 = pid_w * BLK_W
    wi = w0 + tl.arange(0, BLK_W)
    wmask = wi < Wout
    wi = tl.where(wmask, wi, 0)

    out_mask = (oc < COUT) & wmask
    oc = tl.where(oc < COUT, oc, 0)

    acc = tl.zeros((BLK_OUT, BLK_W), dtype=x_ptr.dtype.element_ty)
    for i in tl.static_range(CIN):
        for k in tl.static_range(K):
            xin = wi * S - PAD + D * k
            xin_ok = (xin >= 0) & (xin < W)
            xin_s = tl.where(xin_ok, xin, 0)
            xs = tl.load(x_ptr + i * W + xin_s[None, :])
            ws = tl.load(w_ptr + (oc * CIN + i) * K + k)
            ws = tl.where(xin_ok[None, :], ws, 0.0)
            acc += xs * ws[:, None]

    bias = tl.load(b_ptr + oc)
    acc += bias[:, None]
    acc = tl.where(out_mask, acc, 0.0)
    tl.store(y_ptr + oc[:, None] * Wout + wi[None, :], acc)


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

        for n in range(B):
            BLK_OUT = triton.next_power_of_2(cout)
            BLK_W = 32
            grid = (triton.cdiv(cout, BLK_OUT), triton.cdiv(Wout, BLK_W))
            _conv1d_kernel[grid](
                x[n], w, b, y[n], W, Wout, cin, cout, ks, st, dil, pad,
                BLK_OUT=BLK_OUT, BLK_W=BLK_W,
            )

        if squeeze:
            return y.squeeze(0)
        return y


if __name__ == "__main__":
    # Standalone self-test of the Triton conv against a conv with known weights.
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
    err = (out - ref).abs().max().item()
    print("max abs err vs F.conv1d:", err)
