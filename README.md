# cnn-compression-lab

A hands-on lab comparing post-training quantization, magnitude pruning, and knowledge distillation on small CNNs.

[![CI](https://github.com/Mathos34/cnn-compression-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Mathos34/cnn-compression-lab/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white) ![License](https://img.shields.io/badge/License-MIT-green)

![result](assets/result.png)

## What it does

Trains a teacher CNN on MNIST (or CIFAR-10), then applies three compression techniques side by side and benchmarks all of them on the same axes - checkpoint size on disk, batch-1 inference latency, and top-1 accuracy:

1. **Post-Training Quantization (PTQ INT8)** via `torch.ao.quantization.quantize_dynamic` (Linear layers).
2. **Structured magnitude pruning** of Conv2d filters (50% sparsity, L2 norm) followed by 3 epochs of fine-tuning.
3. **Knowledge distillation** to a smaller student CNN, using a softened-logits KL divergence + cross-entropy mix at temperature T=4.

Every variant is evaluated identically and dropped on the same Pareto plot.

## Why it matters

Compression is the bridge between a research model and a production model. Knowing which technique to reach for when - "do I need quantization, pruning, or distillation, or all three?" - is a basic skill for anyone shipping models on edge devices, mobile, or under serving cost constraints. This lab makes the trade-offs visible at a scale you can run in 15 minutes on a laptop.

## How it works

- **Teacher CNN** (`src/model.py`): 3 conv blocks (64, 128, 256) + adaptive avg pool + 2 FC, 635 k parameters.
- **PTQ dynamic INT8** (`src/compress.py`): wraps `torch.ao.quantization.quantize_dynamic` over all `nn.Linear` modules. Conv2d stays fp32 because vanilla PyTorch CPU dynamic quantization does not cover it.
- **Magnitude pruning**: `torch.nn.utils.prune.ln_structured` with L2 on the output-channel dim of each Conv2d, followed by `prune.remove` to bake the mask in. Then 3 epochs of Adam fine-tuning.
- **Distillation**: a 4x smaller student (160 k params), trained for 10 epochs with `loss = 0.5 * CE(student, label) + 0.5 * T^2 * KL(softmax(student/T) || softmax(teacher/T))`. A baseline student (same arch, no KD) is trained in parallel for comparison.
- **Benchmark**: serialized state-dict size in MB, mean batch-1 latency over 1,000 forward passes after a 50-pass warmup, and top-1 accuracy on the test set.

## Architecture

![architecture](assets/architecture.png)

## Quickstart

```bash
git clone https://github.com/Mathos34/cnn-compression-lab
cd cnn-compression-lab
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python train.py                    # MNIST by default
python train.py --dataset cifar10  # optional, slower
python scripts/make_viz.py
```

End-to-end on MNIST is about 15 minutes on a laptop CPU.

## Results (MNIST, default config)

| Variant | Params | Test acc | Size | Latency (b=1) |
|---|---|---|---|---|
| Teacher (fp32) | 635,530 | **98.69%** | 2.44 MB | 0.83 ms |
| PTQ INT8 (dynamic) | 635,530 | 98.71% | **1.68 MB** | 1.08 ms |
| Pruned 50% + 3-epoch FT | 635,530 | **99.29%** | 2.44 MB | 0.85 ms |
| Student (KD, T=4) | 160,074 | 98.58% | **0.62 MB** | **0.45 ms** |
| Student (no KD, baseline) | 160,074 | 99.01% | 0.62 MB | 0.45 ms |

Honest observations from this run, not the brochure version:

- **PTQ saves 31% of disk size**, not 75%. Vanilla PyTorch dynamic INT8 only quantizes Linear layers; the Conv2d weights stay in fp32. Static PTQ over conv layers requires fused QAT-style models and a calibration loader, which is out of scope here.
- **Pruning kept full size** because `prune.ln_structured` masks weights to zero rather than physically removing channels. Latency is unchanged for the same reason. To actually shrink, you have to rebuild a smaller `nn.Conv2d` and copy the surviving filters - the natural follow-up exercise.
- **The vanilla student matched the KD student** on MNIST. KD shines when the student is too small to fit the data on its own; on MNIST a 160 k CNN is already enough, so KD has no headroom. On CIFAR-10 the gap usually opens.
- **The smaller student is the only variant that improves latency** (45% faster than teacher). Genuine speedups come from genuinely smaller architectures, not from masking weights you still load.

## References

- Hinton, Vinyals, Dean, *Distilling the Knowledge in a Neural Network*, NeurIPS Workshop 2014.
- Han, Mao, Dally, *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding*, ICLR 2016.
- Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR 2018.

## About

Built by Mathis Lacombe, AI Maker at the [Intelligence Lab](https://www.ece.fr/intelligence-lab/), ECE Paris.
[LinkedIn](https://www.linkedin.com/in/mathis-lacombe34/) · [Hugging Face](https://huggingface.co/Mathos34400)
