# Random data projects for learning

Small projects I use to learn machine learning. The deepfake detector is the main one.

| Project | What it does | Result |
|---|---|---|
| [Deepfake detector](deepfake%20classification/main.ipynb) | Tells real photos from deepfakes with a fine-tuned ResNet50 | 99.87% test accuracy, with an important caveat below |
| [Image classifier](animal%20classification/main.ipynb) | A small convolutional network built from scratch for CIFAR-10 | 68.67% test accuracy across 10 classes |
| [Coffee sales](coffee%20clustering/main.ipynb) | Looks at quiet hours and discount costs in coffee shop sales | Exploratory only |

## Deepfake detector

**Data:** 57,071 images from [deepfake-vs-real-60k](https://www.kaggle.com/datasets/prithivsakthiur/deepfake-vs-real-60k) on Kaggle, split 70% training, 15% validation and 15% test.

**Model:** ResNet50 pretrained on ImageNet, with a new two-layer classifier. All layers were trained for 5 epochs with Adam and a learning rate of 0.0001.

**Test results on 8,562 images:**

| | Predicted real | Predicted fake |
|---|---|---|
| **Real** | 4,241 | 4 |
| **Fake** | 7 | 4,310 |

### Why I don't trust 99.87%
A score this high usually means the task is easier than it looks. The file names I listed show fake images saved as `.jpg` and real ones as `.png`. JPEG compression leaves small marks, so the model may have learned the file format instead of signs of a deepfake.

Two other limits:
- The split is random, so similar images could be in both the training and test sets.
- The test images went through the same random flips and colour changes as the training images, so results vary slightly between runs.

### Next steps
- [ ] Save every image in the same format and quality, then retrain
- [ ] Test on a different deepfake dataset
- [ ] Remove random changes from the validation and test images
- [ ] Use heatmaps to see which parts of an image drive the prediction

## Running it
Open a notebook in Jupyter. You need Python 3, PyTorch, torchvision, scikit-learn, pandas, matplotlib and kagglehub. The deepfake notebook downloads its data from Kaggle, and a GPU is strongly recommended.
