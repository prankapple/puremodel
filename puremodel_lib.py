# puremodel_lib.py
"""A tiny, dependency-free character-level name language model.

Usage:
    from puremodel_lib import PureModel

    model = PureModel()
    model.train()
    print(model.generate(25, temperature=0.8))
"""

DEFAULT_NAMES = """
emma olivia ava isabella sophia mia charlotte amelia harper evelyn abigail emily
elizabeth mila ella avery sofia camila aria scarlett victoria madison luna grace
chloe penelope layla riley zoey nora lily eleanor hannah lillian addison aubrey
ellie stella natalie zoe leah hazel violet aurora savannah audrey brooklyn bella
claire skylar lucy paisley everly anna caroline nova genesis emilia kennedy maya
willow kinsley naomi aaliyah elena sarah ariana allison gabriella alice madelyn
cora ruby eva serenity autumn adeline hailey gianna valentina isla eliana quinn
nevaeh ivy sadie piper lydia alexa josephine emery julia delilah arianna vivian
kaylee sophie brielle madeline peyton rylee clara hadley melanie mackenzie reagan
adalynn liliana aubree jade katherine isabelle natalia raelynn maria athena ximena
arya leilani taylor faith rose kylie alexandra mary margaret lyla ashley amaya
eliza brianna bailey andrea khloe jasmine melody iris isabel norah annabelle
valeria emerson adalyn ryleigh eden emersyn anastasia kayla alyssa juliana charlie
esther ariel cecilia valerie alina molly reese aliyah lilly parker finley morgan
sydney jordyn eloise trinity daisy kimberly lauren genevieve sara arabella harmony
elise remi teagan alexis london sloane laila lucia diana juliette sienna elliana
londyn ayla callie gracie josie amara jocelyn daniela everleigh madeline miriam
liam noah oliver james elijah william henry lucas benjamin theodore mateo levi
sebastian daniel jack michael alexander owen asher samuel ethan leo jackson mason
ezra john hudson luca aiden joseph david jacob logan luke julian gabriel grayson
wyatt matthew maverick dylan isaac elias anthony thomas jayden carter santiago
ezekiel charles josiah caleb cooper lincoln miles christopher nathan isaiah kai
joshua andrew angel adrian cameron nolan waylon jaxon roman eli wesley aaron
ryan brooks carson xavier easton harrison jonathan ian axel jeremiah cole ryder
silas sawyer greyson landon declan bennett parker everett jose damian rowan
weston emmett jason knox ronan tobias orion felix archer atlas finn dominic
maxwell beckett colton jude calvin jasper hunter micah miguel victor bryson
elliot kayden nicholas jeremy brandon dean tucker zachary kevin patrick marcus
simon trevor derek martin oscar louis paul arthur peter george edward frank
raymond walter albert harold ralph roy howard fred victor stefan viktor andrei
mihai radu vlad alexandru bogdan cristian dorin ionut marius sorin tudor matei
ana maria elena ioana andreea cristina diana larisa mihaela oana raluca teodora
bianca carina daria denisa irina laura monica roxana simona sorina stefania
""".split()


class RNG:
    """Small xorshift32 pseudo-random number generator."""
    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFF or 1

    def next(self):
        x = self.s
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.s = x
        return x

    def random(self):
        return self.next() / 4294967296.0

    def gauss(self):
        return sum(self.random() for _ in range(12)) - 6.0

    def shuffle(self, values):
        for i in range(len(values) - 1, 0, -1):
            j = self.next() % (i + 1)
            values[i], values[j] = values[j], values[i]


_E = 2.718281828459045
_LN2 = 0.6931471805599453


def exp(x):
    if x > 60:
        x = 60
    if x < -60:
        x = -60
    return _E ** x


def ln(x):
    """Natural logarithm using range reduction and an atanh series."""
    if x <= 1e-30:
        x = 1e-30
    k = 0
    while x > 2.0:
        x /= 2.0
        k += 1
    while x < 0.5:
        x *= 2.0
        k -= 1
    y = (x - 1.0) / (x + 1.0)
    y2 = y * y
    term, total = y, 0.0
    for n in range(20):
        total += term / (2 * n + 1)
        term *= y2
    return 2.0 * total + k * _LN2


def tanh(x):
    if x > 20:
        return 1.0
    if x < -20:
        return -1.0
    a = exp(2.0 * x)
    return (a - 1.0) / (a + 1.0)


def sqrt(x):
    if x <= 0:
        return 0.0
    g = x if x > 1 else 1.0
    for _ in range(40):
        g = 0.5 * (g + x / g)
    return g


def softmax(logits):
    m = max(logits)
    values = [exp(z - m) for z in logits]
    total = sum(values)
    return [v / total for v in values]


class PureModel:
    """Train and sample a small Bengio-style character-level language model."""

    def __init__(self, names=None, block=3, emb=8, hid=48, batch_size=32,
                 steps=700, learning_rate=0.01, seed=1337):
        self.names = list(DEFAULT_NAMES if names is None else names)
        if not self.names:
            raise ValueError("names must contain at least one name")
        self.block = block
        self.emb = emb
        self.hid = hid
        self.batch_size = batch_size
        self.steps = steps
        self.learning_rate = learning_rate
        self.rng = RNG(seed)
        self.words = sorted(set(str(w).lower() for w in self.names if str(w).isalpha()))
        if not self.words:
            raise ValueError("names must contain alphabetic words")
        self.rng.shuffle(self.words)
        self.chars = ['.'] + sorted(set(''.join(self.words)))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)
        self._build_data()
        self._init_parameters()
        self.trained = False

    def _build(self, words):
        xs, ys = [], []
        for word in words:
            ctx = [0] * self.block
            for char in word + '.':
                xs.append(tuple(ctx))
                ys.append(self.stoi[char])
                ctx = ctx[1:] + [self.stoi[char]]
        return xs, ys

    def _build_data(self):
        n_val = max(1, len(self.words) // 10)
        self.X_train, self.Y_train = self._build(self.words[n_val:])
        self.X_val, self.Y_val = self._build(self.words[:n_val])
        if not self.X_train:
            self.X_train, self.Y_train = self._build(self.words)
            self.X_val, self.Y_val = self.X_train, self.Y_train

    def _matrix(self, rows, cols, scale):
        return [[self.rng.gauss() * scale for _ in range(cols)] for _ in range(rows)]

    @staticmethod
    def _zeros(rows, cols):
        return [[0.0] * cols for _ in range(rows)]

    def _init_parameters(self):
        v, h, emb = self.vocab_size, self.hid, self.emb
        self.input_size = self.block * emb
        self.C = self._matrix(v, emb, 0.3)
        self.W1 = self._matrix(h, self.input_size, 1.0 / sqrt(self.input_size))
        self.b1 = [0.0] * h
        self.W2 = self._matrix(v, h, 0.5 / sqrt(h))
        self.b2 = [0.0] * v
        self.params = self.C + self.W1 + [self.b1] + self.W2 + [self.b2]
        self.gC = self._zeros(v, emb)
        self.gW1 = self._zeros(h, self.input_size)
        self.gb1 = [0.0] * h
        self.gW2 = self._zeros(v, h)
        self.gb2 = [0.0] * v
        self.grads = self.gC + self.gW1 + [self.gb1] + self.gW2 + [self.gb2]
        self.m_adam = [[0.0] * len(row) for row in self.params]
        self.v_adam = [[0.0] * len(row) for row in self.params]

    @property
    def parameter_count(self):
        return sum(len(row) for row in self.params)

    def forward(self, context):
        x = []
        for idx in context:
            x.extend(self.C[idx])
        hidden = []
        for j in range(self.hid):
            row, value = self.W1[j], self.b1[j]
            for i in range(self.input_size):
                value += row[i] * x[i]
            hidden.append(tanh(value))
        logits = []
        for k in range(self.vocab_size):
            row, value = self.W2[k], self.b2[k]
            for j in range(self.hid):
                value += row[j] * hidden[j]
            logits.append(value)
        return x, hidden, softmax(logits)

    def _backward(self, context, x, hidden, probs, target, scale):
        dl = probs[:]
        dl[target] -= 1.0
        dl = [d * scale for d in dl]
        dh = [0.0] * self.hid
        for k in range(self.vocab_size):
            d, row, grow = dl[k], self.W2[k], self.gW2[k]
            self.gb2[k] += d
            for j in range(self.hid):
                grow[j] += d * hidden[j]
                dh[j] += d * row[j]
        dx = [0.0] * self.input_size
        for j in range(self.hid):
            dp = dh[j] * (1.0 - hidden[j] * hidden[j])
            self.gb1[j] += dp
            row, grow = self.W1[j], self.gW1[j]
            for i in range(self.input_size):
                grow[i] += dp * x[i]
                dx[i] += dp * row[i]
        for p, idx in enumerate(context):
            grad = self.gC[idx]
            for e in range(self.emb):
                grad[e] += dx[p * self.emb + e]

    def loss(self, xs=None, ys=None, limit=None):
        xs = self.X_val if xs is None else xs
        ys = self.Y_val if ys is None else ys
        n = len(xs) if limit is None else min(limit, len(xs))
        if not n:
            return 0.0
        total = 0.0
        for i in range(n):
            _, _, probs = self.forward(xs[i])
            total -= ln(probs[ys[i]])
        return total / n

    def train(self, steps=None, verbose=False, log_every=100):
        """Train the model and return self."""
        steps = self.steps if steps is None else steps
        if steps < 1:
            raise ValueError("steps must be at least 1")
        if verbose:
            print(f"{len(self.words)} names | vocab={self.vocab_size} | "
                  f"train ex={len(self.X_train)} | val ex={len(self.X_val)}")
            print("parameters:", self.parameter_count)
            print(f"initial loss ~ {self.loss(self.X_train, self.Y_train, 300):.3f} "
                  f"(uniform guess = {ln(self.vocab_size):.3f})")
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        order = list(range(len(self.X_train)))
        self.rng.shuffle(order)
        pos = 0
        for step in range(1, steps + 1):
            for row in self.grads:
                for i in range(len(row)):
                    row[i] = 0.0
            batch_loss = 0.0
            for _ in range(self.batch_size):
                if pos >= len(order):
                    self.rng.shuffle(order)
                    pos = 0
                index = order[pos]
                pos += 1
                context, target = self.X_train[index], self.Y_train[index]
                x, hidden, probs = self.forward(context)
                batch_loss -= ln(probs[target])
                self._backward(context, x, hidden, probs, target,
                               1.0 / self.batch_size)
            lr = self.learning_rate * (1.0 - 0.9 * step / steps)
            c1, c2 = 1.0 - beta1 ** step, 1.0 - beta2 ** step
            for row, grad, m, v in zip(self.params, self.grads,
                                       self.m_adam, self.v_adam):
                for i in range(len(row)):
                    m[i] = beta1 * m[i] + (1 - beta1) * grad[i]
                    v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i]
                    row[i] -= lr * (m[i] / c1) / (sqrt(v[i] / c2) + eps)
            if verbose and (step % log_every == 0 or step == 1 or step == steps):
                print(f"step {step:5d}/{steps} | batch loss "
                      f"{batch_loss / self.batch_size:.3f} | "
                      f"val loss {self.loss(limit=300):.3f}")
        self.trained = True
        return self

    def sample(self, temperature=1.0, max_len=20):
        """Generate one name."""
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        context, output = [0] * self.block, []
        for _ in range(max_len):
            _, _, probs = self.forward(context)
            if temperature != 1.0:
                probs = [p ** (1.0 / temperature) for p in probs]
                total = sum(probs)
                probs = [p / total for p in probs]
            r, acc, nxt = self.rng.random(), 0.0, self.vocab_size - 1
            for i, prob in enumerate(probs):
                acc += prob
                if r < acc:
                    nxt = i
                    break
            if nxt == 0:
                break
            output.append(self.chars[nxt])
            context = context[1:] + [nxt]
        return ''.join(output)

    def generate(self, count=1, temperature=0.8, max_len=20, unique=False):
        """Generate one name or a list of names."""
        if count < 1:
            return []
        results = []
        seen = set(self.words) if unique else set()
        attempts = 0
        while len(results) < count and attempts < count * 20:
            attempts += 1
            name = self.sample(temperature, max_len)
            if name and (not unique or name not in seen):
                results.append(name)
                seen.add(name)
        return results[0] if count == 1 and results else results


def train_model(**kwargs):
    """Convenience function: create, train, and return a PureModel."""
    verbose = kwargs.pop("verbose", False)
    model = PureModel(**kwargs)
    return model.train(verbose=verbose)


if __name__ == "__main__":
    model = PureModel().train()
    print("\\n--- generated names (temperature 0.8) ---")
    for name in model.generate(25, temperature=0.8, unique=True):
        tag = "" if name in model.words else "  (new!)"
        print(name.capitalize() + tag)
