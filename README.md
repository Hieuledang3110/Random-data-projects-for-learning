# Random data projects for learning

Small projects I use to learn machine learning. The deepfake detector is the main one.

| Project | What it does | Result |
|---|---|---|
| [Deepfake detector](deepfake_classification/different_format.ipynb) | Tells real photos from deepfakes with a fine-tuned ResNet50 | 99.87% test accuracy, with an important caveat below |
| [Image classifier](animal_classification/main.ipynb) | A small convolutional network built from scratch for CIFAR-10 | 68.67% test accuracy across 10 classes |
| [Coffee sales](coffee_clustering/main.ipynb) | Looks at quiet hours and discount costs in coffee shop sales | Exploratory only |

## Deepfake detector

**Data:** 57,071 images from [deepfake-vs-real-60k](https://www.kaggle.com/datasets/prithivsakthiur/deepfake-vs-real-60k) on Kaggle, split 70% training, 15% validation and 15% test.

**Model:** ResNet50 pretrained on ImageNet, with a new two-layer classifier. All layers were trained for 5 epochs with Adam and a learning rate of 0.0001.

**Test results on 8,562 images:**

| | Predicted real | Predicted fake |
|---|---|---|
| **Real** | 4,241 | 4 |
| **Fake** | 7 | 4,310 |

### Why I don't trust 99.87%
A score this high usually means the task is easier than it looks. I checked the format of every image with [check_formats.py](deepfake_classification/check_formats.py):

| | Images | Format | Size |
|---|---|---|---|
| **Fake** | 28,596 | All JPEG | Varied |
| **Real** | 28,475 | All PNG | All 512×512 |

The rule "if it is a JPEG, call it fake" gets **100%** of the 57,071 images right without looking at a single face, which beats the model. JPEG compression and resizing leave small marks in the pixels, so the model may have learned those instead of signs of a deepfake. The test images have the same pattern, so the 99.87% cannot rule this out.

[same_format.ipynb](deepfake_classification/same_format.ipynb) trains the same network after saving every image with the same shape, size and JPEG quality. I have not run it on the full dataset yet.

Two other limits:
- The split is random, so similar images could be in both the training and test sets.
- The test images went through the same random flips and colour changes as the training images, so results vary slightly between runs.

### Next steps
- [ ] Run `same_format.ipynb` on the full dataset and compare the result with 99.87%
- [ ] Test on a different deepfake dataset
- [ ] Remove random changes from the validation and test images in `different_format.ipynb` (already done in `same_format.ipynb`)
- [ ] Use heatmaps to see which parts of an image drive the prediction

## Running it
Open a notebook in Jupyter. You need Python 3, PyTorch, torchvision, scikit-learn, pandas, matplotlib and kagglehub. The deepfake notebooks download their data from Kaggle, and a GPU is strongly recommended.

### Deepfake notebooks on a computer with an NVIDIA GPU
The download is 24 GB and unpacks to another 22 GB, so have at least 50 GB free. On Windows:

```powershell
cd deepfake_classification
py -3.12 -m venv .venv
```

Next, install PyTorch with the CUDA command from [pytorch.org](https://pytorch.org/get-started/locally/), using `.\.venv\Scripts\python.exe -m pip` in place of `pip3`. A plain `pip install torch` on Windows gives the CPU version. Then:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m notebook same_format.ipynb
```

The second command must print `True`. If it prints `False`, the notebook will train on the CPU.
