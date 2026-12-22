"""
DeepFER - a minimal, dependency-free (NumPy-only) deep learning engine.

Layers work on NHWC float32 tensors. Every layer implements forward()/backward();
parameters are Param objects holding the weight array (.w) and its gradient (.g).
The engine is deliberately small so every step of the CNN is transparent and auditable.
"""
import numpy as np

DT = np.float32


class Param:
    def __init__(self, w, decay=True):
        self.w = np.ascontiguousarray(w, dtype=DT)
        self.g = np.zeros_like(self.w)
        self.decay = decay      # apply weight decay (not for biases / BN params)
        self.frozen = False     # used for transfer-learning stage 1 (frozen backbone)


class Layer:
    train = True

    def params(self):
        return []


class Conv2D(Layer):
    """3x3 'same' convolution, stride 1, implemented as im2col + one BLAS GEMM."""

    def __init__(self, cin, cout, k=3, rng=None, need_dx=True):
        rng = rng or np.random.default_rng(0)
        self.k, self.cin, self.cout, self.need_dx = k, cin, cout, need_dx
        fan_in = cin * k * k
        self.W = Param(rng.standard_normal((k * k * cin, cout)) * np.sqrt(2.0 / fan_in))  # He init
        self.b = Param(np.zeros(cout), decay=False)

    def params(self):
        return [self.W, self.b]

    def forward(self, x):
        N, H, W, C = x.shape
        k, p = self.k, self.k // 2
        xp = np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))
        cols = np.empty((N, H, W, k, k, C), DT)
        for i in range(k):
            for j in range(k):
                cols[:, :, :, i, j, :] = xp[:, i:i + H, j:j + W, :]
        cols = cols.reshape(N * H * W, k * k * C)
        if self.train:
            self.cache = (cols, x.shape)
        out = cols @ self.W.w
        out += self.b.w
        return out.reshape(N, H, W, self.cout)

    def backward(self, d):
        cols, (N, H, W, C) = self.cache
        self.cache = None
        k, p = self.k, self.k // 2
        d2 = d.reshape(-1, self.cout)
        if not self.W.frozen:
            self.W.g += cols.T @ d2
            self.b.g += d2.sum(0)
        if not self.need_dx:
            return None
        dcols = (d2 @ self.W.w.T).reshape(N, H, W, k, k, C)
        dxp = np.zeros((N, H + 2 * p, W + 2 * p, C), DT)
        for i in range(k):
            for j in range(k):
                dxp[:, i:i + H, j:j + W, :] += dcols[:, :, :, i, j, :]
        return dxp[:, p:p + H, p:p + W, :]


class BatchNormReLU(Layer):
    """Batch normalisation over all axes but the channel axis, fused with ReLU.
    Sums are computed with BLAS GEMV calls and the affine transform is folded into a
    single per-channel scale/shift, which makes this ~3x faster than the textbook form."""

    def __init__(self, c, momentum=0.9, eps=1e-5, relu=True):
        self.gamma = Param(np.ones(c), decay=False)
        self.beta = Param(np.zeros(c), decay=False)
        self.rm, self.rv = np.zeros(c, DT), np.ones(c, DT)
        self.mom, self.eps, self.relu = momentum, eps, relu

    def params(self):
        return [self.gamma, self.beta]

    def forward(self, x):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        M = x2.shape[0]
        if self.train:
            ones = np.ones(M, DT)
            mu = (ones @ x2) / M
            var = np.maximum((ones @ (x2 * x2)) / M - mu * mu, 0)
            self.rm = (self.mom * self.rm + (1 - self.mom) * mu).astype(DT)
            self.rv = (self.mom * self.rv + (1 - self.mom) * var * M / max(M - 1, 1)).astype(DT)
        else:
            mu, var = self.rm, self.rv
        inv = (1.0 / np.sqrt(var + self.eps)).astype(DT)
        a = (self.gamma.w * inv).astype(DT)
        b = (self.beta.w - mu * a).astype(DT)
        y = x2 * a
        y += b
        if self.relu:
            np.maximum(y, 0, out=y)
        if self.train:
            self.cache = (x2, mu.astype(DT), inv, shp, (y > 0) if self.relu else None)
        return y.reshape(shp)

    def backward(self, d):
        x2, mu, inv, shp, mask = self.cache
        self.cache = None
        d2 = d.reshape(-1, shp[-1])
        if mask is not None:
            d2 = d2 * mask
        M = d2.shape[0]
        ones = np.ones(M, DT)
        sd = ones @ d2                         # sum(dy)
        sdx = ones @ (d2 * x2)                 # sum(dy * x)
        s_xh = inv * (sdx - mu * sd)           # sum(dy * xhat)
        if not self.gamma.frozen:
            self.gamma.g += s_xh
            self.beta.g += sd
        A = self.gamma.w * inv
        Bc = -self.gamma.w * inv * inv * s_xh / M
        Cc = -A * sd / M - Bc * mu
        dx = d2 * A.astype(DT)
        dx += x2 * Bc.astype(DT)
        dx += Cc.astype(DT)
        return dx.reshape(shp)


class MaxPool2(Layer):
    def forward(self, x):
        N, H, W, C = x.shape
        xr = x.reshape(N, H // 2, 2, W // 2, 2, C)
        out = xr.max(axis=(2, 4))
        if self.train:
            self.cache = (xr == out[:, :, None, :, None, :], x.shape)
        return out

    def backward(self, d):
        mask, shp = self.cache
        self.cache = None
        dx = mask * d[:, :, None, :, None, :]
        return dx.astype(DT).reshape(shp)


class GlobalAvgPool(Layer):
    def forward(self, x):
        self.shp = x.shape
        return x.mean(axis=(1, 2))

    def backward(self, d):
        N, H, W, C = self.shp
        return np.broadcast_to(d[:, None, None, :] / (H * W), self.shp).astype(DT)


class Flatten(Layer):
    def forward(self, x):
        self.shp = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, d):
        return d.reshape(self.shp)


class Dropout(Layer):
    def __init__(self, p, rng=None):
        self.p = p
        self.rng = rng or np.random.default_rng(1)

    def forward(self, x):
        if not self.train or self.p == 0:
            return x
        self.mask = (self.rng.random(x.shape, dtype=DT) >= self.p) / DT(1 - self.p)
        return x * self.mask

    def backward(self, d):
        if self.p == 0:
            return d
        return d * self.mask


class Dense(Layer):
    def __init__(self, din, dout, rng=None, relu_init=True):
        rng = rng or np.random.default_rng(0)
        scale = np.sqrt(2.0 / din) if relu_init else np.sqrt(1.0 / din)
        self.W = Param(rng.standard_normal((din, dout)) * scale)
        self.b = Param(np.zeros(dout), decay=False)

    def params(self):
        return [self.W, self.b]

    def forward(self, x):
        if self.train:
            self.x = x
        return x @ self.W.w + self.b.w

    def backward(self, d):
        if not self.W.frozen:
            self.W.g += self.x.T @ d
            self.b.g += d.sum(0)
        return d @ self.W.w.T


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def set_train(self, flag):
        for l in self.layers:
            l.train = flag

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, d):
        for l in reversed(self.layers):
            d = l.backward(d)
            if d is None:
                break
        return d

    def params(self):
        return [p for l in self.layers for p in l.params()]

    def state(self):
        st = {}
        for i, l in enumerate(self.layers):
            for j, p in enumerate(l.params()):
                st[f"L{i}_P{j}"] = p.w
            if isinstance(l, BatchNormReLU):
                st[f"L{i}_rm"], st[f"L{i}_rv"] = l.rm, l.rv
        return st

    def load(self, st):
        for i, l in enumerate(self.layers):
            for j, p in enumerate(l.params()):
                p.w[...] = st[f"L{i}_P{j}"]
            if isinstance(l, BatchNormReLU):
                l.rm, l.rv = st[f"L{i}_rm"].copy(), st[f"L{i}_rv"].copy()


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ce_loss(logits, y, n_cls, class_w=None, smooth=0.0):
    """Weighted cross-entropy with label smoothing. Returns (loss, dlogits)."""
    N = len(y)
    p = softmax(logits)
    t = np.full((N, n_cls), smooth / n_cls, DT)
    t[np.arange(N), y] += 1 - smooth
    w = np.ones(N, DT) if class_w is None else class_w[y].astype(DT)
    wsum = w.sum()
    loss = -(w * (t * np.log(p + 1e-8)).sum(1)).sum() / wsum
    d = (p - t) * (w / wsum)[:, None]
    return float(loss), d.astype(DT)


class AdamW:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=1e-4):
        self.params, self.lr, self.b1, self.b2, self.eps, self.wd = params, lr, b1, b2, eps, wd
        self.m = [np.zeros_like(p.w) for p in params]
        self.v = [np.zeros_like(p.w) for p in params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.g.fill(0)

    def step(self):
        self.t += 1
        b1t, b2t = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.frozen:
                continue
            m *= self.b1; m += (1 - self.b1) * p.g
            v *= self.b2; v += (1 - self.b2) * p.g * p.g
            if p.decay and self.wd:
                p.w -= self.lr * self.wd * p.w        # decoupled weight decay
            p.w -= self.lr * (m / b1t) / (np.sqrt(v / b2t) + self.eps)


def build_deepfer(n_out=7, width=(32, 64, 128, 256), drop=0.4, seed=0):
    """DeepFER CNN.
    4 convolutional stages (3x3 conv -> BatchNorm -> ReLU), 2x2 max-pooling after the first
    three stages (48 -> 24 -> 12 -> 6), channel width doubling at each stage (32-64-128-256),
    global-average-pooling head with dropout and a 128-unit bottleneck. ~0.42M parameters."""
    rng = np.random.default_rng(seed)
    c1, c2, c3, c4 = width
    layers = [
        Conv2D(1, c1, rng=rng, need_dx=False), BatchNormReLU(c1), MaxPool2(),   # 48 -> 24
        Conv2D(c1, c2, rng=rng), BatchNormReLU(c2), MaxPool2(),                 # 24 -> 12
        Conv2D(c2, c3, rng=rng), BatchNormReLU(c3), MaxPool2(),                 # 12 -> 6
        Conv2D(c3, c4, rng=rng), BatchNormReLU(c4),                             # 6 x 6 x 256
        GlobalAvgPool(), Dropout(drop, rng),
        Dense(c4, 128, rng=rng), BatchNormReLU(128), Dropout(drop / 2, rng),
        Dense(128, n_out, rng=rng, relu_init=False),
    ]
    return Sequential(layers)
