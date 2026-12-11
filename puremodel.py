# =============================================================================
# name_model.py -- a tiny neural network that learns to invent names.
# Pure Python. ZERO imports. Run:  python name_model.py
#
# Architecture (a small "Bengio-style" character-level language model):
#   previous 3 chars -> embedding lookup -> concat -> tanh hidden layer
#   -> softmax over the next character
# Training: hand-written backprop + Adam optimizer + train/val split.
# Since we can't import random or math, we implement our own PRNG, exp and log.
# =============================================================================

NAMES = """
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

# ---------------------------- hyperparameters --------------------------------
BLOCK  = 3      # how many previous characters the model sees
EMB    = 8      # embedding size per character
HID    = 48     # hidden layer width
BATCH  = 32
STEPS  = 700 
LR_MAX = 0.01   # Adam learning rate (decays linearly to 10%)
SEED   = 1337

# ------------------------- tiny math + RNG toolkit ---------------------------
class RNG:
    """xorshift32 pseudo-random number generator (no 'random' module needed)."""
    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFF or 1
    def next(self):
        x = self.s
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.s = x
        return x
    def random(self):                      # uniform in [0, 1)
        return self.next() / 4294967296.0
    def gauss(self):                       # ~N(0,1) via sum of 12 uniforms
        return sum(self.random() for _ in range(12)) - 6.0
    def shuffle(self, a):                  # Fisher-Yates
        for i in range(len(a) - 1, 0, -1):
            j = self.next() % (i + 1)
            a[i], a[j] = a[j], a[i]

E = 2.718281828459045
LN2 = 0.6931471805599453

def exp(x):
    if x > 60: x = 60
    if x < -60: x = -60
    return E ** x

def ln(x):
    """natural log: range-reduce to [0.5, 2], then atanh series."""
    if x <= 1e-30: x = 1e-30
    k = 0
    while x > 2.0: x /= 2.0; k += 1
    while x < 0.5: x *= 2.0; k -= 1
    y = (x - 1.0) / (x + 1.0)
    y2 = y * y
    term, total = y, 0.0
    for n in range(20):
        total += term / (2 * n + 1)
        term *= y2
    return 2.0 * total + k * LN2

def tanh(x):
    if x > 20: return 1.0
    if x < -20: return -1.0
    a = exp(2.0 * x)
    return (a - 1.0) / (a + 1.0)

def sqrt(x):
    if x <= 0: return 0.0
    g = x if x > 1 else 1.0
    for _ in range(40):
        g = 0.5 * (g + x / g)
    return g

def softmax(logits):
    m = max(logits)
    ex = [exp(z - m) for z in logits]
    s = sum(ex)
    return [e / s for e in ex]

# -------------------------------- data ---------------------------------------
rng = RNG(SEED)
words = sorted(set(NAMES))
rng.shuffle(words)

chars = ['.'] + sorted(set(''.join(words)))       # '.' = start/end marker, index 0
stoi = {c: i for i, c in enumerate(chars)}
V = len(chars)

def build(ws):
    X, Y = [], []
    for w in ws:
        ctx = [0] * BLOCK
        for c in w + '.':
            X.append(tuple(ctx))
            Y.append(stoi[c])
            ctx = ctx[1:] + [stoi[c]]
    return X, Y

n_val = max(1, len(words) // 10)
Xtr, Ytr = build(words[n_val:])
Xva, Yva = build(words[:n_val])
print(f"{len(words)} names | vocab={V} | train ex={len(Xtr)} | val ex={len(Xva)}")

# ------------------------------ parameters -----------------------------------
def matrix(rows, cols, scale):
    return [[rng.gauss() * scale for _ in range(cols)] for _ in range(rows)]
def zeros(rows, cols):
    return [[0.0] * cols for _ in range(rows)]

IN = BLOCK * EMB
C  = matrix(V, EMB, 0.3)                       # embedding table
W1 = matrix(HID, IN, 1.0 / sqrt(IN))
b1 = [0.0] * HID
W2 = matrix(V, HID, 0.5 / sqrt(HID))
b2 = [0.0] * V

params = C + W1 + [b1] + W2 + [b2]             # list of rows (shared references)
gC, gW1, gb1, gW2, gb2 = zeros(V, EMB), zeros(HID, IN), [0.0] * HID, zeros(V, HID), [0.0] * V
grads  = gC + gW1 + [gb1] + gW2 + [gb2]
m_adam = [[0.0] * len(r) for r in params]
v_adam = [[0.0] * len(r) for r in params]
print("parameters:", sum(len(r) for r in params))

# --------------------------- forward / backward ------------------------------
def forward(ctx):
    x = []
    for idx in ctx:
        x.extend(C[idx])
    h = []
    for j in range(HID):
        row, s = W1[j], b1[j]
        for i in range(IN):
            s += row[i] * x[i]
        h.append(tanh(s))
    logits = []
    for k in range(V):
        row, s = W2[k], b2[k]
        for j in range(HID):
            s += row[j] * h[j]
        logits.append(s)
    return x, h, softmax(logits)

def backward(ctx, x, h, probs, y, scale):
    dl = probs[:]
    dl[y] -= 1.0
    dl = [d * scale for d in dl]
    dh = [0.0] * HID
    for k in range(V):
        d, row, grow = dl[k], W2[k], gW2[k]
        gb2[k] += d
        for j in range(HID):
            grow[j] += d * h[j]
            dh[j] += d * row[j]
    dx = [0.0] * IN
    for j in range(HID):
        dp = dh[j] * (1.0 - h[j] * h[j])
        gb1[j] += dp
        row, grow = W1[j], gW1[j]
        for i in range(IN):
            grow[i] += dp * x[i]
            dx[i] += dp * row[i]
    for p, idx in enumerate(ctx):
        g = gC[idx]
        for e in range(EMB):
            g[e] += dx[p * EMB + e]

def avg_loss(X, Y, limit=None):
    n = len(X) if limit is None else min(limit, len(X))
    total = 0.0
    for i in range(n):
        _, _, p = forward(X[i])
        total -= ln(p[Y[i]])
    return total / n

# -------------------------------- sampling -----------------------------------
def sample(temperature=1.0, max_len=20):
    ctx, out = [0] * BLOCK, []
    for _ in range(max_len):
        _, _, p = forward(ctx)
        if temperature != 1.0:                      # p ** (1/T), renormalised
            p = [q ** (1.0 / temperature) for q in p]
            s = sum(p); p = [q / s for q in p]
        r, acc, nxt = rng.random(), 0.0, V - 1
        for i, q in enumerate(p):
            acc += q
            if r < acc:
                nxt = i
                break
        if nxt == 0:
            break
        out.append(chars[nxt])
        ctx = ctx[1:] + [nxt]
    return ''.join(out)

# --------------------------------- training ----------------------------------
print(f"initial loss ~ {avg_loss(Xtr, Ytr, 300):.3f}  (uniform guess = {ln(V):.3f})")
B1, B2, EPS = 0.9, 0.999, 1e-8
order, pos = list(range(len(Xtr))), 0
rng.shuffle(order)

for step in range(1, STEPS + 1):
    for r in grads:
        for i in range(len(r)):
            r[i] = 0.0
    batch_loss = 0.0
    for _ in range(BATCH):
        if pos >= len(order):
            rng.shuffle(order); pos = 0
        k = order[pos]; pos += 1
        ctx, y = Xtr[k], Ytr[k]
        x, h, p = forward(ctx)
        batch_loss -= ln(p[y])
        backward(ctx, x, h, p, y, 1.0 / BATCH)

    lr = LR_MAX * (1.0 - 0.9 * step / STEPS)
    c1, c2 = 1.0 - B1 ** step, 1.0 - B2 ** step
    for r, g, m, v in zip(params, grads, m_adam, v_adam):
        for i in range(len(r)):
            m[i] = B1 * m[i] + (1 - B1) * g[i]
            v[i] = B2 * v[i] + (1 - B2) * g[i] * g[i]
            r[i] -= lr * (m[i] / c1) / (sqrt(v[i] / c2) + EPS)

    if step % 100 == 0 or step == 1:
        print(f"step {step:5d}/{STEPS} | batch loss {batch_loss / BATCH:.3f} | "
              f"val loss {avg_loss(Xva, Yva, 300):.3f}")

# --------------------------------- generate ----------------------------------
print("\n--- generated names (temperature 0.8) ---")
seen = set(words)
for _ in range(25):
    name = sample(0.8)
    tag = "" if name in seen else "  (new!)"
    print(name.capitalize() + tag)
