"""Builds Day1_Handson_Complete.ipynb (to share/run live) and Day1_Handson_Instructor.ipynb (same + speaker notes) from one source.

Cell kinds:
  md       markdown, both versions
  md_i     markdown, instructor only (notes, answers)
  code     code, both versions
  code_ex  core code of each topic (marked 🔍 in the notebook); '# >>>' / '# <<<' marker lines are stripped
"""
import json, re, sys, os

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
C = []
def md(s):      C.append(("md", s.strip("\n")))
def md_i(s):    C.append(("md_i", s.strip("\n")))
def code(s):    C.append(("code", s.strip("\n")))
def code_ex(s): C.append(("code_ex", s.strip("\n")))

# =====================================================================================
TITLE = "# Day 1 Hands-on: CNNs → Transformers → ViT → Diffusion{suffix}"
md(TITLE + r"""
### From convolutions to attention to generative models, in 90 minutes, in PyTorch

**Duration:** 90 min · **Runtime:** Google Colab with a GPU (a free T4 is enough; CPU works but is slower) · **Data:** Fashion-MNIST (28×28, 10 classes)

> **Before anything else:** *Runtime → Change runtime type → T4 GPU*, then run the three setup cells below (the data download takes ~30 s).

| § | Topic | Core code (🔍) | Live experiments (🧪) | Time |
|---|-------|------------------|------------|------|
| 0 | Setup and roadmap | – | – | 0:00 – 0:05 |
| 1 | CNN experiments | 🔍 1 `SmallCNN` | MNIST warm-up (linear vs MLP vs CNN: validation curves, test accuracy, single-image predictions), then on Fashion-MNIST: MLP vs CNN, shift robustness, an ablation | 0:05 – 0:27 |
| 2 | Transformers | 🔍 2a `attention`, 🔍 2b `TransformerBlock` | sequence reversal with / without positions | 0:27 – 0:43 |
| 3 | Vision Transformer (ViT), then image → text | 🔍 3a `patchify`, 🔍 3b `ViT`, 🔍 3.4 captioner (cross-attention decoder) | ViT vs CNN, what attention looks at, captions + where each word looks | 0:43 – 1:08 |
| 4 | Diffusion models | 🔍 4a `q_sample`, 🔍 4b `diffusion_loss` | train (~4 min), sample, guidance | 1:08 – 1:26 |
| 5 | Wrap-up: how the four pieces fit together | – | – | 1:26 – 1:30 |

**How to use this notebook.** Everything is already written: just run the cells from top to bottom. Cells marked **🔍** contain the core idea of each topic in 5–10 lines; the **✅ sanity-check** cell right after each one verifies a property worth knowing (e.g. "attention rows sum to 1", "a transformer block has no notion of order"). Cells marked **🧪** are experiments: before running one, make a prediction, then check it.
Every training run has a fixed **wall-clock budget** (a few seconds to a few minutes), so the whole session fits in 90 minutes whatever hardware you have. Change the numbers in `BUDGET` to train longer at home.

**The thread through the day.** Each section reuses the previous one: the CNN from §1 becomes the baseline for the ViT in §3 *and* the judge of the diffusion samples in §4; the `TransformerBlock` from §2 is the body of the ViT in §3; and the diffusion U-Net in §4 is a CNN with an attention layer in the middle.
""")

md_i(r"""
> 🎓 **Instructor notes (removed from the student version)**
> * Format: you run everything live; students watch (and may run along in their own copy of `Day1_Handson_Complete.ipynb`). Per section: **~5 min explaining the 🔍 code, ~10 min of 🧪 experiments with predictions from the room, ~3 min discussion**.
> * Run the setup cells while you introduce the day (Fashion-MNIST download ~30 s).
> * Training time on stage is about 9 min in total (MNIST warm-up ~30 s, 2 × 40 s CNN/MLP, 40 s ablation, 2 × 20 s transformer, 60 s ViT, 60 s captioner, 240 s diffusion). Fill the waits by explaining the next markdown cell.
> * §1 is now the longest section. If you're behind at 0:27, skip Experiment 1c (the ablation) and the filter plot.
> * Critical path: **start §4 training by ~1:11** and walk through the sampling equations while it runs.
> * Safety net: do a full dry run on a Colab T4 the day before. It saves `tiny_ddpm.pt`; keep it, and if the runtime dies on stage set `LOAD_CHECKPOINT = "tiny_ddpm.pt"` in §4 to skip training. Also keep the executed dry-run notebook open in a second tab, so you can show its outputs if anything breaks.
> * Engagement trick: before every 🧪 cell, ask for a show of hands (e.g. "accuracy with no positional embeddings: 10%, 50% or 99%?").
""")

code(r"""
import math, time, copy, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"            # mixed precision on GPU only (used in §4)
torch.manual_seed(0); np.random.seed(0)

print("PyTorch", torch.__version__, "| device:", device,
      "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "")
if device.type != "cuda":
    print("⚠️  No GPU found: Runtime → Change runtime type → T4 GPU. "
          "Everything still runs on CPU, but the models will be weaker in the same time budget.")

# Wall-clock training budgets in seconds (feel free to raise them at home)
BUDGET = dict(cnn=40, transformer=40, vit=60, caption=60, diffusion=240)
""")

code(r"""
# ---------- small helpers used throughout ----------
def check(cond, msg):
    if not bool(cond):
        raise AssertionError("❌ " + msg)
    print("✅", msg)

def count_params(model):
    return sum(p.numel() for p in model.parameters())

def show_grid(x, nrow=8, title=None, figsize=(8, 4)):
    # x: (B, 1, H, W) images in [-1, 1]
    grid = make_grid(((x.clamp(-1, 1) + 1) / 2).detach().float().cpu(), nrow=nrow, padding=2, pad_value=1.0)
    plt.figure(figsize=figsize); plt.imshow(grid.permute(1, 2, 0).numpy()); plt.axis("off")
    if title: plt.title(title)
    plt.show()
""")

code(r"""
CLASS_NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def load_fmnist(train):
    # Whole split as tensors on the device: x in [-1, 1] with shape (N, 1, 28, 28), y with shape (N,)
    ds = torchvision.datasets.FashionMNIST("./data", train=train, download=True)
    x = ds.data.float().div(255).unsqueeze(1) * 2 - 1
    return x.to(device), ds.targets.clone().to(device)

train_x, train_y = load_fmnist(True)
test_x, test_y = load_fmnist(False)
print("train:", tuple(train_x.shape), "| test:", tuple(test_x.shape))
show_grid(train_x[:32], nrow=16, title="Fashion-MNIST (scaled to [-1, 1])", figsize=(12, 2))
""")

# =====================================================================================
md(r"""
---
# 1 · CNN experiments  ⏱ 22 min (10 min MNIST warm-up + 12 min Fashion-MNIST)

A convolution slides the **same small filter** over every location of the image. That gives a CNN two built-in assumptions (*inductive biases*):

* **Locality:** a unit only looks at a small neighbourhood (its receptive field grows with depth).
* **Weight sharing → translation equivariance:** shifting the input shifts the feature maps, $\;\mathrm{conv}(\mathrm{shift}(x)) = \mathrm{shift}(\mathrm{conv}(x))$. Pooling then turns this into (approximate) translation *invariance* of the prediction.

An MLP on flattened pixels has neither: it must learn separately that a sleeve on the left and a sleeve on the right are the same thing. We will measure what these biases buy us.
""")

code(r"""
def evaluate(model, x, y, bs=1000):
    model.eval(); correct = 0
    with torch.no_grad():
        for i in range(0, len(x), bs):
            correct += (model(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    return correct / len(x)

def random_shift(x, max_shift=3):
    # data augmentation: translate the batch by up to ±max_shift pixels, filling with background (-1)
    H, W = x.shape[-2:]
    p = F.pad(x, (max_shift,) * 4, value=-1.0)
    dx, dy = torch.randint(0, 2 * max_shift + 1, (2,)).tolist()
    return p[..., dy:dy + H, dx:dx + W]

def train_classifier(model, seconds, lr=1e-3, bs=128, augment=False, label=""):
    # trains for a fixed wall-clock budget, then reports test accuracy
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    N, step, losses, t0 = train_x.shape[0], 0, [], time.time()
    while time.time() - t0 < seconds:
        idx = torch.randint(0, N, (bs,), device=device)
        xb, yb = train_x[idx], train_y[idx]
        if augment:
            xb = random_shift(xb)
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        losses.append(loss.item()); step += 1
    acc = evaluate(model, test_x, test_y)
    print(f"{label:>12s} | {count_params(model) / 1e3:7.1f}k params | {step:5d} steps in {seconds}s | test acc {acc:.3f}")
    return dict(model=model, losses=losses, acc=acc)

class MLP(nn.Module):
    # baseline: flatten the 784 pixels, two hidden layers
    def __init__(self, hidden=256, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, num_classes))
    def forward(self, x):
        return self.net(x)
""")

md(r"""
### 🔍 Code 1: a small CNN
Three conv stages, then a linear head on **global-average-pooled** features:

| stage | layers | output shape |
|---|---|---|
| 1 | `Conv2d(1→32, 3×3, padding=1)` → `Norm(32)` → `ReLU` → `MaxPool2d(2)` | 32 × 14 × 14 |
| 2 | `Conv2d(32→64, 3×3, padding=1)` → `Norm(64)` → `ReLU` → `MaxPool2d(2)` | 64 × 7 × 7 |
| 3 | `Conv2d(64→128, 3×3, padding=1)` → `Norm(128)` → `ReLU` | 128 × 7 × 7 |
| head | mean over the spatial dims → `Linear(128→10)` | 10 |

`Norm` is either `BatchNorm2d` or `Identity`, so we can switch BatchNorm off in an ablation below. Global average pooling (instead of flattening) means the head does not care *where* a feature was found, and the network works for any input size.
""")

code_ex(r"""
class SmallCNN(nn.Module):
    def __init__(self, num_classes=10, use_bn=True):
        super().__init__()
        Norm = nn.BatchNorm2d if use_bn else (lambda c: nn.Identity())
        # >>>
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), Norm(32), nn.ReLU(), nn.MaxPool2d(2),     # 28 → 14
            nn.Conv2d(32, 64, 3, padding=1), Norm(64), nn.ReLU(), nn.MaxPool2d(2),    # 14 → 7
            nn.Conv2d(64, 128, 3, padding=1), Norm(128), nn.ReLU(),                   # 7 × 7
        )
        self.head = nn.Linear(128, num_classes)
        # <<<

    def forward(self, x):
        # x: (B, 1, H, W) → logits (B, num_classes)
        # >>>
        h = self.features(x)                    # (B, 128, 7, 7)
        return self.head(h.mean(dim=(2, 3)))    # global average pooling
        # <<<
""")

code(r"""
# ✅ sanity checks for Code 1
m = SmallCNN().to(device)
out = m(test_x[:4])
check(out.shape == (4, 10), "output shape (B, 10)")
check(isinstance(m.features[0], nn.Conv2d) and m.features[0].weight.shape == (32, 1, 3, 3), "first layer is Conv2d(1→32, 3×3)")
check(50_000 < count_params(m) < 150_000, f"about 95k parameters (got {count_params(m) / 1e3:.1f}k)")
check(m(torch.zeros(2, 1, 36, 36, device=device)).shape == (2, 10), "global average pooling: works for any input size")
check(not any(isinstance(l, nn.BatchNorm2d) for l in SmallCNN(use_bn=False).modules()), "use_bn=False removes BatchNorm")
del m
""")

md(r"""
### 🔢 Warm-up on MNIST: linear model vs MLP vs CNN  ⏱ 10 min
Before the harder Fashion-MNIST experiments, the classic first exercise: handwritten digits (60k training, 10k test images, 28×28). We hold out 5k training images as a **validation set**, train three models for a few epochs, watch validation accuracy after every epoch, and only then touch the **test set** once.

* **Linear model** (multinomial logistic regression): one `Linear(784 → 10)` on the raw pixels.
* **MLP**: two hidden layers of 256 units (the `MLP` class above).
* **CNN**: the `SmallCNN` from Code 1.
""")

code(r"""
def load_mnist(train):
    ds = torchvision.datasets.MNIST("./data", train=train, download=True)
    x = ds.data.float().div(255).unsqueeze(1) * 2 - 1                  # (N, 1, 28, 28) in [-1, 1]
    return x.to(device), ds.targets.clone().to(device)

m_x, m_y = load_mnist(True)
m_test_x, m_test_y = load_mnist(False)
gen = torch.Generator().manual_seed(0)
perm = torch.randperm(len(m_x), generator=gen).to(device)
m_val_x, m_val_y = m_x[perm[:5000]], m_y[perm[:5000]]                   # 5k validation images
m_train_x, m_train_y = m_x[perm[5000:]], m_y[perm[5000:]]               # 55k training images
print(f"train {len(m_train_x)} | validation {len(m_val_x)} | test {len(m_test_x)}")

# one example of each class
fig, axs = plt.subplots(1, 10, figsize=(13, 1.8))
for c in range(10):
    i = (m_train_y == c).nonzero()[0].item()
    axs[c].imshow((m_train_x[i, 0].cpu() + 1) / 2, cmap="gray"); axs[c].set_title(f"class {c}"); axs[c].axis("off")
plt.suptitle("MNIST: one example per class", y=1.05); plt.show()
""")

code(r"""
def train_epochs(model, x, y, xv, yv, epochs=5, bs=128, lr=1e-3, label=""):
    # standard epoch-based training; validation accuracy after every epoch
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    hist, t0 = [], time.time()
    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(x), device=device)
        for i in range(0, len(x), bs):
            idx = order[i:i + bs]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        hist.append(evaluate(model, xv, yv))
        print(f"{label:>7s} | epoch {ep + 1} | val acc {hist[-1]:.4f} | {time.time() - t0:5.1f} s")
    return hist

MNIST_EPOCHS = 5
mnist_models = {"Linear": nn.Sequential(nn.Flatten(), nn.Linear(784, 10)), "MLP": MLP(), "CNN": SmallCNN()}
mnist_hist = {name: train_epochs(m, m_train_x, m_train_y, m_val_x, m_val_y, MNIST_EPOCHS, label=name)
              for name, m in mnist_models.items()}
""")

code(r"""
# validation accuracy per epoch, then a single evaluation on the held-out test set
plt.figure(figsize=(6, 3.5))
for name, h in mnist_hist.items():
    plt.plot(range(1, MNIST_EPOCHS + 1), h, "o-", label=name)
plt.xlabel("epoch"); plt.ylabel("validation accuracy"); plt.xticks(range(1, MNIST_EPOCHS + 1))
plt.grid(alpha=.3); plt.legend(); plt.title("MNIST: validation accuracy"); plt.show()

print("Test set (10,000 images, never used for training or model selection):")
for name, m in mnist_models.items():
    print(f"  {name:>6s}: test acc {evaluate(m, m_test_x, m_test_y):.4f} | {count_params(m) / 1e3:6.1f}k params")
""")

code(r"""
# Predictions for single test images: a random one, and one the linear model gets wrong but the CNN gets right
@torch.no_grad()
def probs(m, x):
    m.eval(); return m(x).softmax(-1)[0].cpu()

with torch.no_grad():
    pl = mnist_models["Linear"].eval()(m_test_x).argmax(1)
    pc = mnist_models["CNN"].eval()(m_test_x).argmax(1)
hard = ((pl != m_test_y) & (pc == m_test_y)).nonzero()[0].item()
for idx in [123, hard]:                                     # change 123 to show any other test image
    x1 = m_test_x[idx:idx + 1]
    fig, axs = plt.subplots(1, 4, figsize=(13, 2.6), gridspec_kw=dict(width_ratios=[1, 2, 2, 2]))
    axs[0].imshow((x1[0, 0].cpu() + 1) / 2, cmap="gray"); axs[0].axis("off")
    axs[0].set_title(f"test #{idx}, true = {m_test_y[idx].item()}")
    for ax, (name, m) in zip(axs[1:], mnist_models.items()):
        p = probs(m, x1)
        ax.bar(range(10), p, color=["tab:green" if k == m_test_y[idx].item() else "tab:gray" for k in range(10)])
        ax.set_xticks(range(10)); ax.set_ylim(0, 1)
        ax.set_title(f"{name}: predicts {p.argmax().item()} ({p.max():.2f})")
    plt.tight_layout(); plt.show()
""")

md(r"""
**💬 Discussion (2 min)**
1. All three models are good on MNIST. Why is MNIST almost "too easy" to tell architectures apart? (That is why we now switch to Fashion-MNIST.)
2. The linear model has only ~8k parameters. What exactly can a linear classifier on pixels *not* represent?
3. Why do we pick settings on the validation set and look at the test set only once?
""")

md_i(r"""
> 🎓 **Answers, MNIST warm-up**
> * Expected (RTX 5080, 5 epochs, a few seconds per model): Linear ≈ 0.92, MLP ≈ 0.98, CNN ≈ 0.99 test accuracy.
> 1. Digits are centred, size-normalised and nearly binary, so even pixel-template matching works well; differences between architectures only show up in the last 1–7%.
> 2. A linear model draws one hyperplane per class in pixel space, i.e. it is a single weighted "template" per digit. It cannot model *combinations* (a 7 with or without a crossbar, slanted vs upright styles) or translation; the MLP adds non-linear combinations, the CNN adds locality and weight sharing.
> 3. If we tune on the test set, the test number stops being an unbiased estimate of performance on new data (we overfit to it). Validation = for decisions, test = for the final report.
""")

md(r"""
### 🧪 Experiment 1a: MLP vs CNN at the same training budget
""")

code(r"""
results = {}
results["MLP"] = train_classifier(MLP(), BUDGET["cnn"], label="MLP")
results["CNN"] = train_classifier(SmallCNN(), BUDGET["cnn"], label="CNN")
cnn = results["CNN"]["model"]       # we reuse this model in §3 and §4
""")

md(r"""
### 🧪 Experiment 1b: shift the test images
Neither model saw shifted images during training. Shift each test image horizontally by $-6,\dots,6$ pixels and re-measure accuracy.
""")

code(r"""
SHIFTS = list(range(-6, 7))

def shift_images(x, dx):
    # horizontal translation by dx pixels, filling with background (-1)
    if dx == 0:
        return x
    out = torch.full_like(x, -1.0)
    if dx > 0: out[..., dx:] = x[..., :-dx]
    else:      out[..., :dx] = x[..., -dx:]
    return out

def shift_curve(model, n=2000):
    return [evaluate(model, shift_images(test_x[:n], s), test_y[:n]) for s in SHIFTS]

curves = {name: shift_curve(r["model"]) for name, r in results.items()}

def plot_curves(curves):
    plt.figure(figsize=(6, 3.5))
    for name, c in curves.items():
        plt.plot(SHIFTS, c, "o-", label=name)
    plt.xlabel("horizontal shift (pixels)"); plt.ylabel("test accuracy"); plt.ylim(0, 1)
    plt.grid(alpha=.3); plt.legend(); plt.title("Robustness to translation"); plt.show()

plot_curves(curves)
""")

md(r"""
### 🧪 Experiment 1c: an ablation (change ONE thing)
The default below is the §1a CNN **plus random-shift augmentation**. Ask the room to predict the new shift curve, run it, then (time permitting) change one other thing live:
* `use_bn=False`: how much does BatchNorm help in a short budget?
* `augment=True`: train with random shifts. What happens to the shift curve?
* `lr=1e-2` or `lr=1e-4`: how sensitive is the CNN to the learning rate?
""")

code(r"""
EXP = dict(use_bn=True, augment=True, lr=1e-3)          # ← then change ONE thing
results["my CNN"] = train_classifier(SmallCNN(use_bn=EXP["use_bn"]), BUDGET["cnn"],
                                     lr=EXP["lr"], augment=EXP["augment"], label="my CNN")
curves["my CNN"] = shift_curve(results["my CNN"]["model"])
plot_curves(curves)
""")

code(r"""
# What did the CNN learn? First-layer filters and the feature maps they produce for one image.
w = cnn.features[0].weight.detach().cpu()                       # (32, 1, 3, 3)
with torch.no_grad():
    fmap = cnn.features[:3](test_x[:1]).cpu()[0]               # after conv → norm → ReLU: (32, 28, 28)
fig, axs = plt.subplots(1, 3, figsize=(13, 4), gridspec_kw=dict(width_ratios=[1, 2.2, 2.2]))
axs[0].imshow(((test_x[0, 0].cpu() + 1) / 2), cmap="gray"); axs[0].set_title(CLASS_NAMES[test_y[0]])
axs[1].imshow(make_grid(w, nrow=8, normalize=True, scale_each=True, pad_value=1)[0], cmap="RdBu_r")
axs[1].set_title("32 first-layer 3×3 filters")
axs[2].imshow(make_grid(fmap[:, None], nrow=8, normalize=True, scale_each=True, pad_value=1)[0], cmap="magma")
axs[2].set_title("their feature maps")
for a in axs: a.axis("off")
plt.show()
""")

md(r"""
**💬 Discussion (3 min)**
1. The CNN has ~3× *fewer* parameters than the MLP. Why can it still be more accurate?
2. Why does the CNN's accuracy still drop for large shifts, if convolution is translation-equivariant?
3. What did random-shift augmentation do to the curves? What does that tell you about *built-in* vs *learned* invariance?
""")

md_i(r"""
> 🎓 **Answers, §1**
> 1. Weight sharing: the same 3×3 filters are reused at all 784 locations, so parameters go into *what* to detect rather than *where*. The prior matches the data (local, translation-invariant statistics), so it generalises better from the same number of steps. Typical numbers on a T4 in 40 s: MLP ≈ 0.86–0.88, CNN ≈ 0.89–0.91.
> 2. Equivariance is exact only for convolutions with circular padding and no striding. Max-pooling with stride 2 breaks it for odd shifts, borders cut off content, and the network was trained on centred images only, so the classifier head never saw the shifted feature statistics. The MLP collapses much faster, which is the point.
> 3. Augmentation flattens both curves: invariance can be *learned from data* instead of *built in*. This is exactly the trade-off ViT makes in §3.
""")

# =====================================================================================
md(r"""
---
# 2 · Transformers  ⏱ 16 min

A transformer treats its input as a **set of tokens** $x_1,\dots,x_L\in\mathbb R^D$ and lets every token gather information from every other token with **attention**:

$$\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\Big(\frac{QK^\top}{\sqrt{d}}\Big)V,\qquad Q=XW_Q,\;K=XW_K,\;V=XW_V .$$

Row $i$ of the softmax is a probability distribution saying *how much token $i$ reads from each token $j$*. The $\sqrt d$ keeps the logits at unit scale (if $q,k$ have i.i.d. unit-variance entries, $q^\top k$ has variance $d$). A **mask** can forbid some pairs; the causal mask $j\le i$ turns an encoder into a GPT-style decoder.

**Multi-head attention** runs $H$ attentions with $D/H$ dimensions each in parallel and concatenates them. A **transformer block** (pre-norm, as in GPT-2 and ViT) is

$$x \leftarrow x + \mathrm{MHA}(\mathrm{LN}(x)),\qquad x \leftarrow x + \mathrm{MLP}(\mathrm{LN}(x)).$$

> **Key fact for today:** nothing in a block knows the *order* of the tokens. A block is **permutation-equivariant**: permute the input tokens, and the outputs are permuted the same way. Order must be injected with **positional embeddings**.
""")

md(r"""
### 🔍 Code 2a: scaled dot-product attention, from scratch
`mask` is a boolean tensor broadcastable to `(…, L_q, L_k)`: `True` = *may attend*, `False` = *blocked* (those logits are set to $-\infty$, so they get weight 0 after the softmax). We return the weights too, so we can look at them later. The check compares our 6 lines with PyTorch's fused kernel `F.scaled_dot_product_attention`.
""")

code_ex(r"""
def attention(q, k, v, mask=None):
    # q: (..., L_q, d), k, v: (..., L_k, d)  →  out: (..., L_q, d), weights: (..., L_q, L_k)
    # >>>
    d = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights
    # <<<
""")

code(r"""
# ✅ sanity checks for Code 2a
torch.manual_seed(0)
q, k, v = torch.randn(3, 2, 4, 5, 8, device=device).unbind(0)      # (batch, heads, L, d)
out, wts = attention(q, k, v)
check(out.shape == (2, 4, 5, 8) and wts.shape == (2, 4, 5, 5), "shapes: out (…, L, d), weights (…, L, L)")
check(torch.allclose(wts.sum(-1), torch.ones(2, 4, 5, device=device), atol=1e-5), "each row of the weights sums to 1")
check(torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-4), "matches F.scaled_dot_product_attention")
causal = torch.tril(torch.ones(5, 5, dtype=torch.bool, device=device))
out_c, wts_c = attention(q, k, v, causal)
check(torch.allclose(out_c, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-4), "causal mask matches is_causal=True")
check((wts_c.triu(1) == 0).all(), "no attention to future tokens")
""")

code(r"""
class MultiHeadAttention(nn.Module):
    # provided: project to Q, K, V, split into heads, call YOUR attention(), merge heads
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.last_weights = None                       # kept for visualisation

    def forward(self, x, mask=None):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)  # each (B, H, L, D/H)
        out, w = attention(q, k, v, mask)
        self.last_weights = w.detach()
        return self.proj(out.transpose(1, 2).reshape(B, L, D))
""")

md(r"""
### 🔍 Code 2b: the transformer block (pre-norm)
`forward` is exactly the two residual updates above. The checks demonstrate two facts: the block is **permutation-equivariant**, and thanks to the pre-norm residual design it is the **identity** when its two branches output zero (which is why deep stacks of these train well).
""")

code_ex(r"""
class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def forward(self, x, mask=None):
        # x: (B, L, D) → (B, L, D)
        # >>>
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.mlp(self.norm2(x))
        return x
        # <<<
""")

code(r"""
# ✅ sanity checks for Code 2b
torch.manual_seed(0)
blk = TransformerBlock(32, 4).to(device)
x = torch.randn(2, 7, 32, device=device)
check(blk(x).shape == x.shape, "shape preserved")
perm = torch.randperm(7)
check(torch.allclose(blk(x)[:, perm], blk(x[:, perm]), atol=1e-4), "permutation-equivariant: shuffling the tokens just shuffles the outputs")
with torch.no_grad():
    for p in [blk.attn.proj.weight, blk.attn.proj.bias, blk.mlp[2].weight, blk.mlp[2].bias]:
        p.zero_()
check(torch.allclose(blk(x), x), "pre-norm residuals: with both branches zeroed, the block is the identity")
""")

md(r"""
### 🧪 Experiment 2: reverse a sequence, with and without positions
Task: input 12 random digits, output the same digits **reversed** (`3 1 4 1 5 …` → `… 5 1 4 1 3`). We use an encoder-only transformer that predicts one output digit per position.
Before running: what accuracy do you expect *without* positional embeddings? 10%, 50% or 99%?
""")

code(r"""
SEQ_LEN, VOCAB = 12, 10

class SeqTransformer(nn.Module):
    # token embedding (+ learned positional embedding) → blocks → per-position logits
    def __init__(self, dim=64, depth=2, heads=4, use_pos=True):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, dim)
        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN, dim) * 0.02) if use_pos else None
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, VOCAB)

    def forward(self, idx, mask=None):
        h = self.tok(idx)
        if self.pos is not None:
            h = h + self.pos[:, :idx.shape[1]]
        for blk in self.blocks:
            h = blk(h, mask)
        return self.head(self.norm(h))

def make_batch(task, bs=256):
    x = torch.randint(0, VOCAB, (bs, SEQ_LEN), device=device)
    y = x.flip(1) if task == "reverse" else x.sort(dim=1).values
    return x, y

def train_seq(model, task, seconds, lr=1e-3, label=""):
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    step, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        x, y = make_batch(task)
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
    model.eval()
    with torch.no_grad():
        x, y = make_batch(task, 2000)
        pred = model(x).argmax(-1)
    print(f"{label:>22s} | {step:5d} steps | per-digit acc {(pred == y).float().mean():.3f} "
          f"| whole-sequence acc {(pred == y).all(1).float().mean():.3f}")
    return model

rev_model  = train_seq(SeqTransformer(use_pos=True),  "reverse", BUDGET["transformer"] // 2, label="reverse, with pos")
rev_nopos  = train_seq(SeqTransformer(use_pos=False), "reverse", BUDGET["transformer"] // 2, label="reverse, no pos")
""")

code(r"""
# What does the trained model attend to? One example, every head of every layer.
x, y = make_batch("reverse", 1)
with torch.no_grad():
    pred = rev_model(x).argmax(-1)
print("input :", x[0].tolist()); print("target:", y[0].tolist()); print("output:", pred[0].tolist())
depth, heads = len(rev_model.blocks), rev_model.blocks[0].attn.heads
fig, axs = plt.subplots(depth, heads, figsize=(2.6 * heads, 2.6 * depth))
for l, blk in enumerate(rev_model.blocks):
    for h in range(heads):
        axs[l, h].imshow(blk.attn.last_weights[0, h].cpu(), cmap="Blues", vmin=0, vmax=1)
        axs[l, h].set_title(f"layer {l}, head {h}", fontsize=9); axs[l, h].set_xticks([]); axs[l, h].set_yticks([])
fig.supxlabel("key position j (read from)"); fig.supylabel("query position i")
plt.tight_layout(); plt.show()
""")

md(r"""
**💬 Discussion (3 min)**
1. Explain the no-position result using the permutation-equivariance check from Code 2b. Is ~10% what you'd predict, or a bit more? Why?
2. Which pattern do you see in the attention maps of the trained model, and why is it the natural solution?
3. 🧪 *If you have time:* change the task to `"sort"`. Would a **causal** mask (`torch.tril(...)`, GPT-style) still allow sorting? Try it live: pass `mask=` through `train_seq` by editing one line.
""")

md_i(r"""
> 🎓 **Answers, §2**
> 1. Without positions, output $i$ is a function of token $x_i$ and the *set* of all tokens only; it cannot know it is at position $i$, so it cannot know which input to copy. It can do clearly better than 1/10 (measured: 0.26) by guessing digits that occur often in the sequence, or the token itself (correct when $x_i = x_{L-1-i}$).
> 2. One head (usually in layer 0 or 1) shows a clean **anti-diagonal**: query $i$ reads key $L-1-i$. Attention is a learned, content- or position-based *routing*; here the routing is purely positional.
> 3. No. With a causal mask, position 0 can only see $x_0$, but the smallest element may come later. Sorting needs the whole sequence; that is why decoders generate *one token at a time*, feeding outputs back in.
> * Measured on an RTX 5080 (20 s each): with pos 1.000 per digit and per sequence; without pos 0.26 per digit, 0.00 per sequence.
""")

# =====================================================================================
md(r"""
---
# 3 · Vision Transformer (ViT)  ⏱ 18 min (+ 7 min image → text)

ViT (Dosovitskiy et al., 2021) applies the §2 transformer to images with almost no changes:

1. Cut the image into non-overlapping $p\times p$ **patches** (here $p=4$: a 28×28 image → $7\times7=49$ patches of $16$ pixels).
2. **Embed** each flattened patch with one linear layer (equivalent to a conv with kernel = stride = $p$).
3. Prepend a learned **`[CLS]` token** and add learned **positional embeddings** (49 + 1 of them).
4. Run the transformer blocks; classify from the final `[CLS]` token.

Compared to the CNN, ViT has **no locality and no weight-sharing prior** beyond the patch embedding: every patch can attend to every other from layer 1, and 2-D structure must be learned through the positional embeddings. More flexible, but more data-hungry.
""")

md(r"""
### 🔍 Code 3a: patchify
Turn `(B, C, H, W)` into `(B, N, C·p·p)` with $N=(H/p)(W/p)$: patches ordered row by row (left→right, top→bottom), each flattened in `(C, p, p)` order. It is just one `reshape`, one `permute` and one `reshape`; no learning happens here. The cell after it shows what the model actually "sees".
""")

code_ex(r"""
def patchify(x, p):
    # x: (B, C, H, W) → (B, N, C*p*p)
    B, C, H, W = x.shape
    # >>>
    x = x.reshape(B, C, H // p, p, W // p, p)         # B, C, h, p, w, p
    x = x.permute(0, 2, 4, 1, 3, 5)                   # B, h, w, C, p, p
    return x.reshape(B, (H // p) * (W // p), C * p * p)
    # <<<
""")

code(r"""
# ✅ sanity checks for Code 3a
xx = torch.randn(2, 3, 12, 8, device=device)
pp = patchify(xx, 4)
check(pp.shape == (2, 6, 48), "shape (B, N, C·p·p)")
check(torch.equal(pp[:, 0], xx[:, :, :4, :4].reshape(2, -1)), "first patch is the top-left 4×4 block, flattened as (C, p, p)")
check(torch.equal(pp[:, 1], xx[:, :, :4, 4:8].reshape(2, -1)), "second patch is to its right (row-major order)")
check(torch.equal(pp, F.unfold(xx, kernel_size=4, stride=4).transpose(1, 2)), "matches F.unfold")
""")

code(r"""
# What ViT sees: one image cut into 7×7 = 49 patches of 4×4 pixels, shown in token order
patches = patchify(test_x[:1], 4)[0].view(-1, 1, 4, 4)            # (49, 1, 4, 4)
show_grid(patches, nrow=7, title="49 tokens (row-major order)", figsize=(4, 4))
show_grid(patches, nrow=49, title="...which the transformer sees as a sequence", figsize=(14, 1))
""")

md(r"""
### 🔍 Code 3b: the whole ViT
patchify + linear embed → prepend `[CLS]` → add `self.pos` → the **same `TransformerBlock` as §2** → `LayerNorm` → linear head on token 0. Note how little is image-specific: only `patchify` and the patch embedding.
""")

code_ex(r"""
class ViT(nn.Module):
    def __init__(self, img_size=28, patch=4, in_ch=1, num_classes=10, dim=64, depth=4, heads=4):
        super().__init__()
        self.patch = patch
        n = (img_size // patch) ** 2
        self.embed = nn.Linear(in_ch * patch * patch, dim)              # patch embedding
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))                 # [CLS] token
        self.pos = nn.Parameter(torch.randn(1, n + 1, dim) * 0.02)      # positions for CLS + n patches
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        # x: (B, C, H, W) → logits (B, num_classes)
        # >>>
        tokens = self.embed(patchify(x, self.patch))                    # (B, N, D)
        cls = self.cls.expand(x.shape[0], -1, -1)                       # (B, 1, D)
        h = torch.cat([cls, tokens], dim=1) + self.pos                  # (B, N+1, D)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h[:, 0]))
        # <<<
""")

code(r"""
# ✅ sanity checks for Code 3b
torch.manual_seed(0)
vit = ViT().to(device)
out = vit(test_x[:4])
check(out.shape == (4, 10), "output shape (B, 10)")
check(vit.blocks[0].attn.last_weights.shape[-1] == 50, "the blocks see 49 patch tokens + 1 CLS token")
out.sum().backward()
check(vit.cls.grad is not None and vit.cls.grad.abs().sum() > 0, "the CLS token receives gradient")
check(vit.pos.grad is not None and vit.pos.grad.abs().sum() > 0, "the positional embeddings are used")
check(torch.allclose(vit(test_x[:4])[1], vit(test_x[1:2])[0], atol=1e-4), "samples in a batch don't interact")
print(f"ViT parameters: {count_params(vit) / 1e3:.1f}k (CNN: {count_params(cnn) / 1e3:.1f}k)")
""")

md(r"""
### 🧪 Experiment 3: ViT vs CNN
Same data, similar budget. Predict before you run: which one wins, and which one is more robust to shifts?
""")

code(r"""
results["ViT"] = train_classifier(ViT(), BUDGET["vit"], lr=1e-3, label="ViT")
vit = results["ViT"]["model"]
curves["ViT"] = shift_curve(vit)
print("\n".join(f"{k:>8s}: {r['acc']:.3f}" for k, r in results.items()))
plot_curves({k: curves[k] for k in ["MLP", "CNN", "ViT"]})
""")

code(r"""
# (left) cosine similarity between the learned positional embeddings: one small 7×7 map per patch
# (right) what the CLS token attends to in the last layer, averaged over heads
g = 28 // vit.patch
pos = F.normalize(vit.pos[0, 1:].detach(), dim=-1)
sim = (pos @ pos.T).cpu()                                            # (49, 49)
fig = plt.figure(figsize=(14, 5))
sub = fig.add_gridspec(1, 2, width_ratios=[1, 1.6])
gs = sub[0].subgridspec(g, g, wspace=.05, hspace=.05)
for i in range(g * g):
    ax = fig.add_subplot(gs[i // g, i % g]); ax.imshow(sim[i].view(g, g), cmap="viridis", vmin=-1, vmax=1); ax.axis("off")
gs2 = sub[1].subgridspec(2, 6, wspace=.05, hspace=.1)
vit.eval()
with torch.no_grad():
    pred = vit(test_x[:6]).argmax(1)
att = vit.blocks[-1].attn.last_weights[:, :, 0, 1:].mean(1).view(-1, 1, g, g)
att = F.interpolate(att, size=28, mode="nearest").cpu()
for i in range(6):
    a = fig.add_subplot(gs2[0, i]); a.imshow((test_x[i, 0].cpu() + 1) / 2, cmap="gray"); a.axis("off")
    a.set_title(CLASS_NAMES[pred[i]], fontsize=9)
    a = fig.add_subplot(gs2[1, i]); a.imshow(att[i, 0], cmap="inferno"); a.axis("off")
fig.suptitle("ViT: positional-embedding similarity (left) and last-layer CLS attention (right)")
plt.show()
""")

md(r"""
**💬 Discussion (3 min)**
1. ViT was never told the patches form a 2-D grid. What does the positional-similarity plot show it learned anyway?
2. Why does ViT usually lose to the CNN here, but win at ImageNet-21k / JFT scale?
3. Two cheap fixes for small-data ViTs you could try at home: augmentation (`augment=True`), and a convolutional stem instead of the linear patch embedding. Which inductive bias does each add back?
""")

md_i(r"""
> 🎓 **Answers, §3**
> 1. Each patch's embedding is most similar to its neighbours, and similarity decays along rows and columns: the 2-D topology is rediscovered from data. (After only ~1 min of training the pattern is visible but noisy; it gets cleaner with longer training.)
> 2. Inductive bias vs data. The CNN's locality/equivariance prior is correct for images, so it is sample-efficient. ViT must *learn* these regularities; with enough data, the more flexible model catches up and overtakes (Dosovitskiy et al.: ViT beats ResNets only when pre-trained on 14M–300M images). Measured on an RTX 5080: CNN 0.905, ViT 0.887 (a T4 gets fewer steps, so expect a slightly larger gap).
> 3. Augmentation adds (learned) translation invariance; a conv stem adds locality and weight sharing at the input (cf. "Early convolutions help transformers see better", Xiao et al., 2021). DeiT showed heavy augmentation + distillation makes ViT trainable on ImageNet-1k alone.
""")

md(r"""
---
## 3.4 · From image to text: a ViT that writes captions  ⏱ 7 min

So far the ViT outputs **one label**. To output **a sentence**, we keep the ViT as an **encoder** and add a small transformer **decoder** that writes the caption one word at a time. This is the recipe behind real captioners (e.g. BLIP, and the image side of GPT-4V-style models):

* **Encoder:** the ViT we just trained. Instead of only the `[CLS]` token, we keep **all 50 output tokens** (one per patch + CLS) as the decoder's "memory".
* **Decoder block** = the §2 block with one extra sub-layer:
  1. **causal self-attention** over the words written so far (the causal mask from Code 2a: a word may not look at future words),
  2. **cross-attention**: queries come from the words, keys/values come from the image tokens, so every word can *look at the image*,
  3. the MLP.
* **Training (teacher forcing):** feed `<bos> a dark small` and predict `a dark small sneaker`, i.e. next-token prediction with cross-entropy, exactly like a GPT.
* **Inference:** start from `<bos>`, repeatedly append the most likely next word (greedy decoding) until `<eos>`.

**Data.** Fashion-MNIST has no captions, so we make simple ones from each image: `a {bright|dark} {small|large} {class}`, where *bright/dark* and *small/large* compare the garment's mean brightness and area to the median of its class. The model has to read all three facts off the pixels.
""")

code(r"""
# ---------- captions for Fashion-MNIST ----------
CLASS_WORDS = [["t-shirt"], ["trouser"], ["pullover"], ["dress"], ["coat"],
               ["sandal"], ["shirt"], ["sneaker"], ["bag"], ["ankle", "boot"]]
VOCAB_WORDS = ["<pad>", "<bos>", "<eos>", "a", "bright", "dark", "small", "large"] + sorted({w for ws in CLASS_WORDS for w in ws})
W2I = {w: i for i, w in enumerate(VOCAB_WORDS)}
PAD, BOS, EOS = W2I["<pad>"], W2I["<bos>"], W2I["<eos>"]
CAP_LEN = 7                                          # <bos> a tone size word (word) <eos>

def garment_stats(x):
    fg = x > -0.8                                    # foreground pixels
    area = fg.float().mean(dim=(1, 2, 3))
    bright = (x * fg).sum(dim=(1, 2, 3)) / fg.sum(dim=(1, 2, 3)).clamp(min=1)
    return area, bright

_area, _bright = garment_stats(train_x)
MED_AREA = torch.stack([_area[train_y == c].median() for c in range(10)])
MED_BRIGHT = torch.stack([_bright[train_y == c].median() for c in range(10)])

def make_captions(x, y):
    area, bright = garment_stats(x)
    seq = torch.full((len(x), CAP_LEN), PAD, dtype=torch.long, device=x.device)
    seq[:, 0], seq[:, 1] = BOS, W2I["a"]
    seq[:, 2] = torch.where(bright > MED_BRIGHT[y], W2I["bright"], W2I["dark"])
    seq[:, 3] = torch.where(area > MED_AREA[y], W2I["large"], W2I["small"])
    for c, words in enumerate(CLASS_WORDS):
        m = y == c
        for j, w in enumerate(words):
            seq[m, 4 + j] = W2I[w]
        seq[m, 4 + len(words)] = EOS
    return seq

def to_text(seq):
    words = []
    for i in seq.tolist():
        if i == EOS: break
        if i not in (BOS, PAD): words.append(VOCAB_WORDS[i])
    return " ".join(words)

train_cap, test_cap = make_captions(train_x, train_y), make_captions(test_x, test_y)
print("vocabulary:", len(VOCAB_WORDS), "words")
for i in range(4):
    print(f"  {to_text(train_cap[i]):28s}  tokens = {train_cap[i].tolist()}")
""")

code_ex(r"""
class CrossAttention(nn.Module):
    # queries from the text tokens, keys/values from the image tokens; reuses our attention() from §2
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q, self.kv, self.proj = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.last_weights = None

    def forward(self, x, mem):
        B, L, D = x.shape; M, H = mem.shape[1], self.heads
        q = self.q(x).view(B, L, H, D // H).transpose(1, 2)                          # (B, H, L, D/H)
        k, v = self.kv(mem).view(B, M, 2, H, D // H).permute(2, 0, 3, 1, 4)          # each (B, H, M, D/H)
        out, w = attention(q, k, v)                                                  # w: (B, H, L, M)
        self.last_weights = w.detach()
        return self.proj(out.transpose(1, 2).reshape(B, L, D))

class DecoderBlock(nn.Module):
    # the §2 block + a cross-attention sub-layer in the middle
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.norm1, self.self_attn = nn.LayerNorm(dim), MultiHeadAttention(dim, heads)
        self.norm2, self.cross_attn = nn.LayerNorm(dim), CrossAttention(dim, heads)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim))

    def forward(self, x, mem, mask):
        x = x + self.self_attn(self.norm1(x), mask)      # 1. look at previous words (causal)
        x = x + self.cross_attn(self.norm2(x), mem)      # 2. look at the image
        x = x + self.mlp(self.norm3(x))                  # 3. think
        return x

class Captioner(nn.Module):
    def __init__(self, dim=64, heads=4, dec_depth=2):
        super().__init__()
        self.enc = ViT(dim=dim, heads=heads)                                         # same architecture as §3
        self.tok = nn.Embedding(len(VOCAB_WORDS), dim)
        self.pos = nn.Parameter(torch.randn(1, CAP_LEN, dim) * 0.02)
        self.dec = nn.ModuleList([DecoderBlock(dim, heads) for _ in range(dec_depth)])
        self.norm, self.out = nn.LayerNorm(dim), nn.Linear(dim, len(VOCAB_WORDS))

    def encode(self, x):
        # the ViT forward pass from Code 3b, but keep ALL output tokens instead of classifying from CLS
        e = self.enc
        h = torch.cat([e.cls.expand(x.shape[0], -1, -1), e.embed(patchify(x, e.patch))], dim=1) + e.pos
        for blk in e.blocks:
            h = blk(h)
        return e.norm(h)                                                             # (B, 50, D)

    def forward(self, x, seq, mem=None):
        mem = self.encode(x) if mem is None else mem
        L = seq.shape[1]
        h = self.tok(seq) + self.pos[:, :L]
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=seq.device))
        for blk in self.dec:
            h = blk(h, mem, causal)
        return self.out(self.norm(h))                                                # (B, L, vocab)

@torch.no_grad()
def generate(model, x):
    # greedy decoding: start from <bos>, append the most likely next word until every caption has ended
    model.eval()
    mem = model.encode(x)                                # encode the image once, reuse at every step
    seq = torch.full((len(x), 1), BOS, dtype=torch.long, device=x.device)
    for _ in range(CAP_LEN - 1):
        nxt = model(x, seq, mem)[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], dim=1)
        if (seq == EOS).any(1).all():
            break
    return seq
""")

code(r"""
# ✅ sanity checks: shapes, and the causal mask really hides the future
torch.manual_seed(0)
_cap = Captioner().to(device)
_x, _s = test_x[:3], test_cap[:3, :-1]
logits = _cap(_x, _s)
check(logits.shape == (3, CAP_LEN - 1, len(VOCAB_WORDS)), "one next-word distribution per position")
_s2 = _s.clone(); _s2[:, 3:] = W2I["bag"]                       # change the words AFTER position 2
check(torch.allclose(_cap(_x, _s2)[:, :3], logits[:, :3], atol=1e-5), "causal: predictions at positions 0–2 ignore later words")
check(_cap.dec[0].cross_attn.last_weights.shape[-1] == 50, "every word cross-attends to the 50 image tokens")
del _cap
""")

md(r"""
### 🧪 Train the captioner (60 s)
We **start the encoder from the ViT trained in §3**, so it already knows what garments look like (a tiny version of using a pretrained vision backbone). Prediction first: which of the three facts (*bright/dark*, *small/large*, *class*) will be hardest to get right?
""")

code(r"""
def train_captioner(model, seconds, lr=1e-3, bs=128):
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    step, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        idx = torch.randint(0, train_x.shape[0], (bs,), device=device)
        seq = train_cap[idx]
        logits = model(train_x[idx], seq[:, :-1])                     # teacher forcing: input = caption shifted right
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), seq[:, 1:].reshape(-1), ignore_index=PAD)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
    print(f"{step} steps in {seconds}s | last loss {loss.item():.3f}")
    return model

captioner = Captioner()
captioner.enc.load_state_dict(vit.state_dict())                       # reuse the §3 ViT as the image encoder
captioner = train_captioner(captioner, BUDGET["caption"])

# evaluate on 2000 test images
n = 2000
pred = generate(captioner, test_x[:n])
pred_txt = [to_text(s) for s in pred]
true_txt = [to_text(s) for s in test_cap[:n]]
exact = np.mean([p == t for p, t in zip(pred_txt, true_txt)])
def part_acc(part):                                                 # "a dark small ankle boot" → [a, dark, small, ankle boot]
    return np.mean([p.split()[part] == t.split()[part] for p, t in zip(pred_txt, true_txt)])
print(f"exact caption: {exact:.3f} | tone: {part_acc(slice(1, 2)):.3f} | size: {part_acc(slice(2, 3)):.3f} "
      f"| class: {part_acc(slice(3, None)):.3f}")
""")

code(r"""
# Captions for test images the model has never seen (green = exactly right)
k = 10
fig, axs = plt.subplots(1, k, figsize=(2 * k, 2.6))
for i in range(k):
    axs[i].imshow((test_x[i, 0].cpu() + 1) / 2, cmap="gray"); axs[i].axis("off")
    axs[i].set_title(f"{pred_txt[i]}\n(true: {true_txt[i]})", fontsize=8,
                     color="green" if pred_txt[i] == true_txt[i] else "red")
plt.tight_layout(); plt.show()
""")

code(r"""
# Where does each generated word look? Last decoder layer's cross-attention (avg over heads, CLS token dropped)
i = 0
seq = generate(captioner, test_x[i:i + 1])
words = [VOCAB_WORDS[t] for t in seq[0, 1:].tolist()]
with torch.no_grad():
    captioner(test_x[i:i + 1], seq[:, :-1])                          # one pass to record the attention weights
att = captioner.dec[-1].cross_attn.last_weights[0].mean(0)[:, 1:]   # (L, 49)
g = 28 // captioner.enc.patch
fig, axs = plt.subplots(1, len(words) + 1, figsize=(2.2 * (len(words) + 1), 2.4))
axs[0].imshow((test_x[i, 0].cpu() + 1) / 2, cmap="gray"); axs[0].set_title("image"); axs[0].axis("off")
for j, w in enumerate(words):
    a = F.interpolate(att[j].view(1, 1, g, g), size=28, mode="nearest")[0, 0].cpu()
    axs[j + 1].imshow((test_x[i, 0].cpu() + 1) / 2, cmap="gray")
    axs[j + 1].imshow(a, cmap="inferno", alpha=0.6); axs[j + 1].axis("off")
    axs[j + 1].set_title(f'writing "{w}"', fontsize=9)
plt.tight_layout(); plt.show()
""")

md(r"""
**💬 Discussion (2 min)**
1. Which fact did our captioner find hardest, and why? (Look at how *bright/dark* and *small/large* were defined.)
2. In the attention plot, do the class words look at different patches than *bright* or *small*?
3. Our model can only ever say 16 different words. What has to change to caption real photos like BLIP (Li et al., 2022), which has exactly this encoder–decoder design? (Hint: data, vocabulary, scale; not the architecture.)
""")

md_i(r"""
> 🎓 **Answers, §3.4**
> 1. Measured on an RTX 5080: exact caption ≈ 0.79, tone ≈ 0.95, size ≈ 0.89, class ≈ 0.89. Size is the hardest: it is relative to the class median, so garments near the median are genuinely ambiguous (label noise by construction), and the model must also know the class to judge "small *for a coat*". Tone is easy because mean brightness is a simple global statistic. Class ≈ the ViT accuracy, as expected since the encoder *is* the §3 ViT.
> 2. Often the attribute words spread attention over the whole garment (area/brightness are global properties), while class words focus on discriminative parts (heel of a boot, sleeves, collar). With 60 s of training the maps are noisy; don't over-sell them.
> 3. Same architecture; what changes is data (hundreds of millions of image–text pairs), a subword vocabulary (~30k tokens), and model size (BLIP-base ≈ 250M params vs our ~0.3M). Mention that multimodal LLMs follow the same pattern: a ViT encoder whose tokens are fed to a language model.
""")

# =====================================================================================
md(r"""
---
# 4 · Diffusion models  ⏱ 18 min

So far we *recognised* images. Now we *generate* them. A diffusion model learns to **undo a fixed, gradual noising process**.

**Forward process (no parameters).** With a schedule $\beta_1,\dots,\beta_T$, $\alpha_t = 1-\beta_t$ and $\bar\alpha_t=\prod_{s\le t}\alpha_s$, the noisy image at step $t$ can be sampled in one shot:

$$q(x_t\mid x_0)=\mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\;(1-\bar\alpha_t)I\big)\quad\Longleftrightarrow\quad x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\;\;\epsilon\sim\mathcal N(0,I).$$

$\bar\alpha_t$ falls from $\approx1$ (clean) to $\approx0$ (pure noise) as $t$ goes from $1$ to $T=1000$.

**Training.** A network $\epsilon_\theta(x_t,t,y)$ learns to predict the noise that was added (Ho et al., 2020):

$$\mathcal L=\mathbb E_{x_0,\,t\sim\mathcal U\{1..T\},\,\epsilon}\big\|\epsilon-\epsilon_\theta(x_t,t,y)\big\|^2 .$$

**Sampling.** Start from $x_T\sim\mathcal N(0,I)$ and denoise step by step with the learned $\epsilon_\theta$ (code provided). With probability 10% we replace the label $y$ by a "null" label during training, so the *same* network is both conditional and unconditional. That enables **classifier-free guidance**: $\tilde\epsilon=\epsilon_\theta(x_t,t,\varnothing)+w\,[\epsilon_\theta(x_t,t,y)-\epsilon_\theta(x_t,t,\varnothing)]$.

The network is a small **U-Net**: a CNN (§1) that goes down to 7×7, applies **self-attention over the 49 positions** (§2/§3), and comes back up with skip connections.
""")

code(r"""
T = 1000
betas = torch.linspace(1e-4, 0.02, T, device=device)          # linear schedule (Ho et al., 2020)
alphas = 1 - betas
alpha_bars = torch.cumprod(alphas, dim=0)                     # code index t = 0..T-1 ↔ paper step t+1
""")

md(r"""
### 🔍 Code 4a: sample from $q(x_t\mid x_0)$ in one shot
Every element of the batch has its **own** $t$, so `alpha_bars[t]` is reshaped to `(B, 1, 1, 1)` to broadcast over the image. The row of images below shows the same garment at increasing $t$.
""")

code_ex(r"""
def q_sample(x0, t, noise):
    # x0: (B, C, H, W), t: (B,) long, noise: like x0  →  x_t = sqrt(ᾱ_t) x0 + sqrt(1 - ᾱ_t) ε
    # >>>
    ab = alpha_bars[t].view(-1, 1, 1, 1)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise
    # <<<
""")

code(r"""
# ✅ sanity checks for Code 4a
t = torch.tensor([0, 10, 500, 999], device=device)
ones, zeros = torch.ones(4, 1, 2, 2, device=device), torch.zeros(4, 1, 2, 2, device=device)
check(torch.allclose(q_sample(ones, t, zeros)[:, 0, 0, 0], alpha_bars[t].sqrt()), "signal part: sqrt(ᾱ_t) x0, with a different t per element")
check(torch.allclose(q_sample(zeros, t, ones)[:, 0, 0, 0], (1 - alpha_bars[t]).sqrt()), "noise part: sqrt(1-ᾱ_t) ε")
x0 = train_x[:1].repeat(8, 1, 1, 1)
ts = torch.tensor([0, 50, 100, 200, 300, 500, 700, 999], device=device)
show_grid(q_sample(x0, ts, torch.randn_like(x0)), nrow=8, title="forward process: t = " + ", ".join(str(int(s) + 1) for s in ts), figsize=(12, 2))
""")

md(r"""
### 🔍 Code 4b: the whole training loss in 6 lines
1. Draw $t\sim\mathcal U\{0,\dots,T-1\}$ (one per image) and $\epsilon\sim\mathcal N(0,I)$.
2. Build $x_t$ with `q_sample`.
3. With probability `p_uncond` = 10%, replace the label by `model.null_class` (this is what makes classifier-free guidance possible later).
4. Return the MSE between `model(x_t, t, y)` and $\epsilon$.

That's it: regression on noise. The check uses a dummy "model" that records what it is given.
""")

code_ex(r"""
def diffusion_loss(model, x0, y, p_uncond=0.1):
    B = x0.shape[0]
    # >>>
    t = torch.randint(0, T, (B,), device=x0.device)
    noise = torch.randn_like(x0)
    x_t = q_sample(x0, t, noise)
    drop = torch.rand(B, device=x0.device) < p_uncond
    y = torch.where(drop, torch.full_like(y, model.null_class), y)
    return F.mse_loss(model(x_t, t, y), noise)
    # <<<
""")

code(r"""
# ✅ sanity checks for Code 4b
class _Spy(nn.Module):
    # dummy model: records its inputs, predicts zero noise
    null_class = 10
    def forward(self, x, t, y=None):
        self.x, self.t, self.y = x, t, y
        return torch.zeros_like(x)

torch.manual_seed(0)
spy = _Spy()
x0s = torch.zeros(20000, 1, 2, 2, device=device)
ys = torch.randint(0, 10, (20000,), device=device)
loss = diffusion_loss(spy, x0s, ys)
check(abs(loss.item() - 1) < 0.05, f"predicting 0 gives loss ≈ E[ε²] = 1 (got {loss.item():.3f})")
check(spy.t.dtype == torch.long and spy.t.min() >= 0 and spy.t.max() < T and spy.t.unique().numel() > 900, "t ~ U{0..T-1}, one per image")
check(spy.x.std() > 0.3, "the model sees noisy x_t, not x0")
frac = (spy.y == 10).float().mean().item()
check(0.08 < frac < 0.12, f"about 10% of labels replaced by the null class (got {frac:.3f})")
keep = spy.y != 10
check(torch.equal(spy.y[keep], ys[keep]) and (ys != 10).all(), "other labels unchanged, and y not modified in place")
""")

code(r"""
# ---------- the denoising network (provided): a small U-Net, 28 → 14 → 7 (+attention) → 14 → 28 ----------
def timestep_embedding(t, dim, max_period=10000):
    # sinusoidal embedding of the timestep, as for token positions in the original Transformer
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, in_ch), nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, out_ch)                             # inject (t, y) into every block
        self.norm2, self.conv2 = nn.GroupNorm(8, out_ch), nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x))) + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class TinyUNet(nn.Module):
    def __init__(self, ch=64, num_classes=10):
        super().__init__()
        e = 4 * ch; self.ch = ch
        self.time_mlp = nn.Sequential(nn.Linear(ch, e), nn.SiLU(), nn.Linear(e, e))
        self.null_class = num_classes                                     # extra "no label" token
        self.class_emb = nn.Embedding(num_classes + 1, e)
        self.inc = nn.Conv2d(1, ch, 3, padding=1)
        self.d1, self.down1 = ResBlock(ch, ch, e), nn.Conv2d(ch, ch, 3, stride=2, padding=1)                # 28 → 14
        self.d2, self.down2 = ResBlock(ch, 2 * ch, e), nn.Conv2d(2 * ch, 2 * ch, 3, stride=2, padding=1)    # 14 → 7
        self.m1, self.m2 = ResBlock(2 * ch, 2 * ch, e), ResBlock(2 * ch, 2 * ch, e)
        self.attn_norm = nn.GroupNorm(8, 2 * ch)
        self.attn = nn.MultiheadAttention(2 * ch, 4, batch_first=True)    # attention over the 7×7 = 49 positions
        self.u2 = ResBlock(4 * ch, 2 * ch, e)                             # up 7 → 14, concat skip from d2
        self.u1 = ResBlock(3 * ch, ch, e)                                 # up 14 → 28, concat skip from d1
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, y=None):
        if y is None:
            y = torch.full((x.shape[0],), self.null_class, device=x.device, dtype=torch.long)
        emb = self.time_mlp(timestep_embedding(t, self.ch)) + self.class_emb(y)
        h1 = self.d1(self.inc(x), emb)                                    # (B,  ch, 28, 28)
        h2 = self.d2(self.down1(h1), emb)                                 # (B, 2ch, 14, 14)
        h = self.m1(self.down2(h2), emb)                                  # (B, 2ch,  7,  7)
        B, Cc, H, W = h.shape
        a = self.attn_norm(h).flatten(2).transpose(1, 2)                  # (B, 49, 2ch): pixels as tokens
        h = h + self.attn(a, a, a, need_weights=False)[0].transpose(1, 2).reshape(B, Cc, H, W)
        h = self.m2(h, emb)
        h = self.u2(torch.cat([F.interpolate(h, scale_factor=2), h2], dim=1), emb)
        h = self.u1(torch.cat([F.interpolate(h, scale_factor=2), h1], dim=1), emb)
        return self.out(h)

unet = TinyUNet().to(device)
print(f"U-Net parameters: {count_params(unet) / 1e6:.2f} M")
check(unet(train_x[:4], torch.randint(0, T, (4,), device=device), train_y[:4]).shape == (4, 1, 28, 28), "U-Net output has the image's shape")
""")

md(r"""
### 🧪 Train (~4 min on a T4)
Provided loop: mixed precision, gradient clipping, and an **EMA** copy of the weights that we sample from (diffusion samples are very sensitive to weight noise). While it runs, read the sampler below.
""")

code(r"""
LOAD_CHECKPOINT = None              # e.g. "tiny_ddpm.pt" to skip training

ema = copy.deepcopy(unet).eval().requires_grad_(False)
if LOAD_CHECKPOINT and os.path.exists(LOAD_CHECKPOINT):
    ckpt = torch.load(LOAD_CHECKPOINT, map_location=device)
    unet.load_state_dict(ckpt["model"]); ema.load_state_dict(ckpt["ema"]); dlosses = ckpt["losses"]
    print("loaded", LOAD_CHECKPOINT)
else:
    opt = torch.optim.AdamW(unet.parameters(), lr=2e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    dlosses, step, t0 = [], 0, time.time()
    unet.train()
    while time.time() - t0 < BUDGET["diffusion"]:
        idx = torch.randint(0, train_x.shape[0], (128,), device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = diffusion_loss(unet, train_x[idx], train_y[idx])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        with torch.no_grad():                                         # EMA with warm-up
            decay = min(0.999, (1 + step) / (10 + step))
            for pe, p in zip(ema.parameters(), unet.parameters()):
                pe.lerp_(p, 1 - decay)
        dlosses.append(loss.item()); step += 1
        if step % 500 == 0:
            el = time.time() - t0
            print(f"step {step:5d} | loss {np.mean(dlosses[-500:]):.4f} | {step / el:5.1f} it/s | {el:4.0f}/{BUDGET['diffusion']} s")
    torch.save({"model": unet.state_dict(), "ema": ema.state_dict(), "losses": dlosses}, "tiny_ddpm.pt")
    print(f"done: {step} steps, checkpoint saved to tiny_ddpm.pt")

unet.eval()
k = max(1, len(dlosses) // 100)
plt.figure(figsize=(6, 2.5)); plt.plot(np.convolve(dlosses, np.ones(k) / k, mode="valid")); plt.yscale("log")
plt.xlabel("step"); plt.ylabel("MSE"); plt.title("diffusion training loss (smoothed)"); plt.show()
""")

md(r"""
### Sampling (provided)
Each reverse step first estimates the clean image, $\hat x_0=\big(x_t-\sqrt{1-\bar\alpha_t}\,\tilde\epsilon\big)/\sqrt{\bar\alpha_t}$, then draws $x_{t-1}$ from the Gaussian posterior $q(x_{t-1}\mid x_t,\hat x_0)$:

$$x_{t-1}=\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\hat x_0+\frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t+\sigma_t z,\qquad \sigma_t^2=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t .$$

The conditional and unconditional predictions are computed in one batched forward pass and combined with guidance weight $w$ ($w=0$: unconditional, $w=1$: plain conditional, $w>1$: guided).
""")

code(r"""
@torch.no_grad()
def sample(net, y, w=3.0):
    net.eval()
    x = torch.randn(len(y), 1, 28, 28, device=device)
    y_null = torch.full_like(y, net.null_class)
    for i in reversed(range(T)):
        t = torch.full((len(y),), i, device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            e = net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, y_null])).float()
        e_c, e_u = e.chunk(2)
        eps = e_u + w * (e_c - e_u)                                       # classifier-free guidance
        ab, a, b = alpha_bars[i], alphas[i], betas[i]
        ab_prev = alpha_bars[i - 1] if i > 0 else torch.tensor(1.0, device=device)
        x0_hat = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
        mean = (ab_prev.sqrt() * b / (1 - ab)) * x0_hat + (a.sqrt() * (1 - ab_prev) / (1 - ab)) * x
        x = mean + ((1 - ab_prev) / (1 - ab) * b).sqrt() * torch.randn_like(x) if i > 0 else mean
    return x

torch.manual_seed(0)
y_grid = torch.arange(10, device=device).repeat_interleave(8)              # 8 samples per class
samples = sample(ema, y_grid, w=3.0)
show_grid(samples, nrow=8, title="EMA samples, w = 3 (one row per class: " + ", ".join(CLASS_NAMES) + ")", figsize=(6, 8))
""")

md(r"""
### 🧪 Does guidance help? Let the §1 CNN be the judge
We sample 20 images per class with different guidance weights $w$ and ask the CNN we trained in §1 whether it recognises the **intended** class.
""")

code(r"""
y_eval = torch.arange(10, device=device).repeat_interleave(20)
for w in [0.0, 1.0, 3.0]:
    torch.manual_seed(1)
    xs = sample(ema, y_eval, w=w)
    with torch.no_grad():
        acc = (cnn.eval()(xs).argmax(1) == y_eval).float().mean().item()
    print(f"w = {w:3.1f} | CNN agrees with the intended class: {acc:.2f}   (chance = 0.10)")
    show_grid(xs[::20][:10], nrow=10, title=f"w = {w}", figsize=(10, 1.5))
""")

md(r"""
**💬 Discussion (3 min)**
1. With $w=0$ the CNN "accuracy" is low even if the images look fine. Why is that expected?
2. What do you trade away as $w$ grows? (Look at the variety within each row.)
3. Where in this U-Net are the ideas from §1, §2 and §3?
""")

md_i(r"""
> 🎓 **Answers, §4**
> 1. $w=0$ is *unconditional* sampling: the label is ignored, so agreement with the "intended" class is ≈ chance (0.10) even for good images. This is a nice sanity check of the guidance mechanism.
> 2. Fidelity vs diversity: $\tilde\epsilon$ sharpens $p(y\mid x)^w$, so samples become more prototypical and higher-contrast, and diversity within a class drops. Typical judge agreement after 4 min on a T4: $w=1$ ≈ 0.7–0.85, $w=3$ ≈ 0.9+.
> 3. §1: the U-Net is a CNN (local convs, weight sharing, down/up-sampling). §2: self-attention at 7×7 treats the 49 positions as tokens, and the timestep embedding is the Transformer's sinusoidal positional encoding. §3: modern image diffusion models (DiT, Peebles & Xie 2023; Stable Diffusion 3) replace the U-Net by a ViT on (latent) patches.
> * Point people to `Diffusion_Handson_Student.ipynb` (the 2.5 h deep-dive in this folder) for the ELBO derivation, DDIM, and a proper guidance study.
""")

# =====================================================================================
md(r"""
---
# 5 · Wrap-up  ⏱ 4 min

| | CNN | Transformer | ViT | Diffusion U-Net |
|---|---|---|---|---|
| unit of computation | local filter | token, attention over all tokens | patch token | conv + attention |
| built-in bias | locality, translation equivariance | permutation equivariance (needs positions) | almost none (patches + learned positions) | locality + global attention at low resolution |
| what we saw | beats MLP with fewer params; fails under large shifts unless augmented | no positions ⇒ cannot reverse; attention maps = routing | learns 2-D layout from data; weaker than CNN on small data; + a cross-attention decoder ⇒ writes captions | learns to denoise ⇒ generates; guidance trades diversity for fidelity |

**Take-home ideas (pick one)**
1. Give ViT a convolutional stem and augmentation. Can you close the gap to the CNN?
2. Turn `SeqTransformer` into a tiny GPT: causal mask + next-token prediction on a text file. (The §3.4 decoder is already one, plus cross-attention.)
3. Make the captions harder: add position words ("left", "top") by shifting images, and see whether cross-attention starts to localise.
4. Work through `Diffusion_Handson_Student.ipynb` in this folder: cosine schedule, ELBO, DDIM (20× faster sampling), and a full guidance study.
5. *For the RL-minded:* a transformer over (state, action, return) tokens with a causal mask is a Decision Transformer (Chen et al., 2021); a diffusion model over action sequences is Diffusion Policy (Chi et al., 2023). Both reuse exactly today's blocks.
""")

# =====================================================================================
SOL = re.compile(r"^([ \t]*)# >>>\n.*?^[ \t]*# <<<\n?", re.S | re.M)

def to_source(s):
    lines = s.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]

def build(instructor):
    cells = []
    for kind, s in C:
        if kind == "md_i" and not instructor:
            continue
        if kind in ("md", "md_i"):
            if s.startswith(TITLE):
                s = s.replace(TITLE, TITLE.format(suffix=" (Instructor copy, with speaker notes)" if instructor else ""), 1)
            cells.append({"cell_type": "markdown", "metadata": {}, "source": to_source(s)})
        else:
            if kind == "code_ex":
                # complete demo notebook: keep the code, drop the markers
                s = re.sub(r"^[ \t]*# (>>>|<<<)\n", "", s + "\n", flags=re.M).rstrip("\n")
                s = "# 🔍 core code\n" + s
            cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": to_source(s)})
    return {"cells": cells,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}

for name, instr in [("Day1_Handson_Complete.ipynb", False), ("Day1_Handson_Instructor.ipynb", True)]:
    nb = build(instr)
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"c{i:03d}"
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(name, len(nb["cells"]), "cells")
