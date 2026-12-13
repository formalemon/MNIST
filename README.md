# MNIST, done properly

**[Draw a digit →](https://formalemon.github.io/MNIST/)**

Two neural networks read your handwriting live, in the browser: the MLP I
built for a college course in 2023, and the CNN that fixes it.

[![The project page: a 7 drawn on the pad, both models reading it, and what the CNN's filters see](docs/preview.png)](https://formalemon.github.io/MNIST/)

## Results

Both models are tested on the MNIST test set, and on a messy copy of it:
the same 10,000 digits shifted, turned, sheared, resized and inked thicker
or thinner, the way digits drawn with a mouse or a finger come out.

| | Parameters | Tidy test set | Messy test set |
| --- | ---: | ---: | ---: |
| MLP, 2023 (784-128-128-10, dropout) | 118k | 97.91% | **58.4%** |
| CNN, 2026 (3 conv + 2 dense) | 426k | **99.53%** | **98.87%** |

The 2023 model looked fine on paper and failed on real handwriting. It
had only ever seen digits centred the MNIST way, and an MLP has no notion
that a stroke moved two pixels left is still the same stroke.

## What changed since 2023

The original README listed what was wrong. Each item is now done:

- [x] **A CNN** instead of an MLP: three 3x3 convolution layers, max
      pooling, two dense layers.
- [x] **Data augmentation** that looks like real handwriting: random
      rotation, shear, scale, shift, and thicker or thinner strokes, made
      fresh for every batch.
- [x] **A learning-rate schedule**: one-cycle, with label smoothing.
- [x] **An interface, in real time**: [the project page](https://formalemon.github.io/MNIST/)
      runs both models on an interactive canvas, in plain JavaScript,
      with no server. The drawing is centred by its centre of mass in a
      20x20 box, as MNIST itself was made.
- [x] **The report, updated**: the page has the evaluation (confusion
      matrix, the most confident mistakes, a PCA of what the CNN learnt).

## Run it

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r train/requirements.txt
python train/mnist.py --data data/mnist --out docs   # about 4 minutes on a laptop CPU
python -m http.server --directory docs               # then open http://localhost:8000
```

Or open [train/mnist.ipynb](train/mnist.ipynb) in
[Colab](https://colab.research.google.com/github/formalemon/MNIST/blob/main/train/mnist.ipynb).
Seeds are fixed, so the numbers above come out the same.

## Layout

- `train/mnist.py`: data, both models, augmentation, training, evaluation,
  export of the weights as float16
- `docs/`: the project page (GitHub Pages). `nn.js` is the forward pass
  (convolution, pooling, dense layers) in about a hundred lines;
  `pad.js` turns strokes into a 28x28 MNIST-style image
- `college-project/`: the original 2023 notebook and report, for CS3203
  (Data Science and Machine Learning)

MNIST is by Yann LeCun, Corinna Cortes and Christopher Burges.
