# Day 1 Hands-on: CNNs → Transformers → ViT → Diffusion

A 90-minute live PyTorch demo session. The notebook is complete: the instructor runs it in front of the class, explains the core code of each topic (5–10 lines, marked 🔍), and runs short experiments (🧪) after asking the room to predict the result. Students do not write code; they can run along in their own copy if they like.

## Files

| File | For | What it is |
|---|---|---|
| `Day1_Handson_Complete.ipynb` | everyone | The complete 90-minute notebook, ready to run and to share with students |
| `Day1_Handson_Instructor.ipynb` | instructor | The same notebook plus speaker notes: timing, pacing tips and answers to the discussion questions. Don't share this one |
| `Diffusion_Handson_Student.ipynb` / `_Instructor.ipynb` | take-home | 2.5-hour deep dive on diffusion (ELBO, DDIM, classifier-free guidance study) |
| `tools/build_notebooks.py` | instructor | Generates both Day-1 notebooks from one source. Edit it, then run `python tools/build_notebooks.py .` |

## Schedule (90 min)

| Time | § | Topic | Core code shown (🔍) | Live experiments (🧪) |
|---|---|---|---|---|
| 0:00 – 0:05 | 0 | Setup and roadmap | – | data download |
| 0:05 – 0:27 | 1 | CNN experiments | `SmallCNN` | MNIST warm-up: one example per class, linear vs MLP vs CNN validation curves, test accuracy, single-image predictions; then MLP vs CNN, shift-robustness test, own ablation (BatchNorm / augmentation / learning rate), filter visualisation |
| 0:27 – 0:43 | 2 | Transformers | `attention`, `TransformerBlock` | Sequence reversal with vs without positional embeddings, attention maps |
| 0:43 – 1:08 | 3 | Vision Transformer, then image → text | `patchify`, `ViT`, captioner (ViT encoder + text decoder with cross-attention) | ViT vs CNN (accuracy and shift robustness), learned position embeddings, CLS attention; train a captioner in 60 s, caption test images, see where each word looks |
| 1:08 – 1:26 | 4 | Diffusion | `q_sample`, `diffusion_loss` | Train a tiny class-conditional DDPM (~4 min), sample, guidance graded by the §1 CNN |
| 1:26 – 1:30 | 5 | Wrap-up | – | – |

Each section reuses the previous one: the §1 CNN is the ViT baseline and the judge of the diffusion samples, the §2 `TransformerBlock` is the body of the ViT, the trained ViT becomes the image encoder of the captioner, and the diffusion U-Net is a CNN with attention in the middle.

## Running it (instructor, and students who want to run along)

1. Open `Day1_Handson_Complete.ipynb` in Google Colab (*File → Upload notebook*, or *File → Open notebook → GitHub* if the repository is public).
2. *Runtime → Change runtime type → T4 GPU*.
3. Run the three setup cells. Fashion-MNIST downloads automatically (~30 s).

No installation is needed on Colab. Locally: Python 3.10+, `torch>=2.3`, `torchvision`, `matplotlib`, `numpy`. Everything runs on CPU too; the training budgets are wall-clock based, so models will just be weaker.

## Instructor checklist

- [ ] Do a full dry run of `Day1_Handson_Instructor.ipynb` on a Colab T4 and note the accuracies / timings (training budgets are in `BUDGET` in the first code cell).
- [ ] Keep the `tiny_ddpm.pt` checkpoint from the dry run: if the runtime dies on stage, set `LOAD_CHECKPOINT = "tiny_ddpm.pt"` in §4 to skip the 4-minute training.
- [ ] Keep the executed dry-run notebook open in a second tab as a backup for every output.
- [ ] Before each 🧪 cell, ask the room for a prediction (show of hands).
- [ ] Start §4 training by about 1:10 and explain the sampler while it runs. Total on-stage training time is about 9 minutes.
