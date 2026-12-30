# Random data projects for learning

Small projects I use to learn machine learning and data analysis. Each one has a short summary, its result and what I learned from it. The deepfake detector is the main one.

| Project | What it does | Result | Lesson |
|---|---|---|---|
| [Deepfake detector](#deepfake-detector) | Tells deepfakes from real photos with a fine-tuned ResNet50 | 99.87% test accuracy, then 99.92% with every image in the same format | A near-perfect score is a reason to check the data |
| [Image classifier](#image-classifier) | Sorts CIFAR-10 images into 10 classes with a small network built from scratch | 68.67% test accuracy | A falling training loss does not show how well a model handles new images |
| [Coffee sales](#coffee-sales) | Looks at repeat customers, quiet hours and discount costs | Exploratory only | An estimate is only as good as its assumptions |

## Deepfake detector

**In short:** I fine-tuned a ResNet50 to tell deepfakes from real photos, and it scored 99.87%. That looked too good, so I checked the files. Every fake was a JPEG and every real photo was a PNG, so file type alone gave the answer away. I saved all the images in one format and trained again, and it still scored 99.92%. File type may not be the whole explanation, but I can't rule it out, because the fakes had already been compressed once. I would not trust the model on new images until it is tested on a different dataset.

**Notebooks:** [original images](deepfake_classification/different_format.ipynb) and [same format for every image](deepfake_classification/same_format.ipynb)

**Data:** 57,071 images from [deepfake-vs-real-60k](https://www.kaggle.com/datasets/prithivsakthiur/deepfake-vs-real-60k) on Kaggle, split 70% training, 15% validation and 15% test.

**Model:** ResNet50 pretrained on ImageNet, with a new two-layer classifier. All layers were trained for 5 epochs with Adam and a learning rate of 0.0001.

### Results
Each experiment was tested on 8,562 images:

| Experiment | Test accuracy | Real images called fake | Fake images called real |
|---|---|---|---|
| Original images | 99.87% | 4 of 4,245 | 7 of 4,317 |
| Same format for every image | 99.92% | 2 of 4,351 | 5 of 4,211 |

The two experiments use different random splits, so the small gap between them does not mean the second model is better.

### Why I don't trust these scores
A score this high usually means the task is easier than it looks. I checked every image with [check_formats.py](deepfake_classification/check_formats.py):

| | Images | Format | Size |
|---|---|---|---|
| **Fake** | 28,596 | All JPEG | Varied |
| **Real** | 28,475 | All PNG | All 512×512 |

The rule "if it is a JPEG, call it fake" gets **100%** of these images right without looking at a single face. The model only sees pixels, but JPEG compression and resizing leave small marks in them. It may have learned those marks instead of signs of a deepfake.

To test this, I cropped every image to a square, resized it to 224×224 and saved it as a JPEG at the same quality. The accuracy stayed just as high, so format and shape may not be the whole explanation. They are not ruled out either: the fakes were already JPEGs, so they have been compressed twice and may still carry traces of the first round.

Two other limits:
- Both splits are random, so similar images could be in the training and test sets.
- In the first experiment, the test images went through the same random flips and colour changes as the training images, so its results vary slightly between runs. The second experiment fixes this.

### What I learned
Check how the data was put together before trusting a score. One follow-up test is not enough to settle the question.

### Next steps
- [x] Train on images that all have the same format and compare the result with 99.87%
- [ ] Test on a different deepfake dataset
- [ ] Use heatmaps to see which parts of an image drive the prediction
- [ ] Check for similar images across the training and test sets

## Image classifier

**Notebook:** [animal_classification/main.ipynb](animal_classification/main.ipynb)

A convolutional network built from scratch in PyTorch and trained for 30 epochs on CIFAR-10, a set of 32×32 images covering animals and vehicles.

**Result:** 68.67% accuracy on the 10,000 test images. Guessing at random would score about 10%.

**What I learned:** The training loss was still falling at epoch 30, but I did not measure accuracy on unseen images along the way. I can't tell whether the last epochs helped or the network was starting to memorise the training images. A validation set, like the one in the deepfake project, would show this.

## Coffee sales

**Notebook:** [coffee_clustering/main.ipynb](coffee_clustering/main.ipynb)

A look at 3,898 sales from the [coffee sales](https://www.kaggle.com/datasets/ihelon/coffee-sales) dataset on Kaggle, asking whether loyalty coupons or quiet-hour discounts could be worthwhile.

**Result:**
- 771 of 1,316 cards were used only once.
- Hours 6, 7 and 23 were the quietest, each more than one standard deviation below the average number of sales per hour.

**What I learned:** The coupon estimate assumes every one-time customer comes back once more, so it is a best case. The discount costs assume no extra sales, so they don't show whether a discount would pay off. A small trial would answer both better than past sales can.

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
