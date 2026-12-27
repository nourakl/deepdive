# DeepDive: Underwater Species Classifier

CC 511 Artificial Intelligence course project. Given a picture of one underwater object, the model says which of 10 classes it is: holothurian (sea cucumber), echinus (sea urchin), scallop, starfish, fish, corals, diver, cuttlefish, turtle or jellyfish.

**Final model: DenseNet121 + MobileNetV2 ensemble, 95.0% test accuracy** on 3,000 pictures the model had never seen. Our enhancement step, multi-scale input, scored 95.1% (one picture more), but needs 14.3 M parameters instead of 9.6 M.

![The ten classes](docs/classes.png)

## Final results on the test set

| Option | Accuracy | Precision | Recall | F1 | Parameters | ms per picture |
|---|---|---|---|---|---|---|
| Model A: our hand-crafted CNN | 0.742 | 0.757 | 0.742 | 0.741 | **1.0 M** | **0.5** |
| MobileNetV2, 224 px | 0.915 | 0.917 | 0.915 | 0.914 | 2.4 M | 2.5 |
| Model B: DenseNet121, 128 px | 0.935 | 0.936 | 0.935 | 0.935 | 7.2 M | 2.8 |
| DenseNet121, 224 px | 0.943 | 0.943 | 0.943 | 0.943 | 7.2 M | 6.6 |
| **Final model: DenseNet121 + MobileNetV2, 224 px** | **0.950** | **0.950** | **0.950** | **0.950** | 9.6 M | 9.1 |
| Model B + multi-scale (highest accuracy) | 0.951 | 0.951 | 0.951 | 0.951 | 14.3 M | 9.5 |
| Ensemble of all three networks | 0.949 | 0.950 | 0.949 | 0.949 | 16.8 M | 12.0 |

Precision, recall and F1 are averages over the 10 classes. Time was measured on a Kaggle GPU.

**Which is best overall?**

* **Highest accuracy:** DenseNet121 with multi-scale input. This is also our enhancement step, because it answers a problem in our dataset (object size).
* **Best balance, and our final model:** DenseNet121 + MobileNetV2. It gets only one picture fewer right out of 3,000, which is no real difference, and it has a third fewer parameters. The speed is almost the same (9.1 ms against 9.5 ms), because DenseNet121 at 224 px takes most of the time in both.
* **Best when speed matters:** DenseNet121 at 128 px. It is over three times faster than the multi-scale model and loses 1.6 points.
* **Smallest pretrained option:** MobileNetV2 at 224 px, with 2.4 M parameters and 91.5%.
* More networks are not always better: adding a third one did not help.

![Confusion matrices](docs/confusion_matrices.png)

## Data

[RUOD](https://github.com/xiaoDetection/RUOD) is an object **detection** dataset, with many boxed objects per photo. We turned it into a classification dataset:

1. Remove boxes with a side under 48 px.
2. Keep at most one object of each class per photo, the largest.
3. Take the same number from every class. The original data is imbalanced: fish has almost five times as many objects as jellyfish.
4. Cut a square around the object and resize it.

| Set | Pictures | Used for |
|---|---|---|
| Train | 5,599 | Learning |
| Validation | 1,401 | Choosing settings |
| Test | 3,000 (300 per class) | One final measurement |

Pictures cut from the same photo always stay in the same set, to avoid data leakage. Training pictures are randomly flipped, rotated, zoomed, and changed in contrast and brightness.

## Everything we tried

### 1. Which pretrained model?

Frozen models, 5-fold cross-validation at 128 px.

| Model | Accuracy | Parameters |
|---|---|---|
| **DenseNet121** | **0.903** | 7.0 M |
| EfficientNetB0 | 0.888 | 4.1 M |
| ResNet50 | 0.881 | 23.6 M |
| MobileNetV2 | 0.871 | 2.3 M |

Our rule was to take the smallest model within one point of the best. No other model was that close, so Model B is DenseNet121. ResNet50 is the largest but came third.

### 2. Teams of models (average of their probabilities)

| Team | Accuracy |
|---|---|
| All four | 0.930 |
| MobileNetV2 + EfficientNetB0 + DenseNet121 | 0.925 |
| EfficientNetB0 + DenseNet121 + ResNet50 | 0.924 |
| MobileNetV2 + DenseNet121 + ResNet50 | 0.922 |
| MobileNetV2 + EfficientNetB0 + ResNet50 | 0.920 |
| **MobileNetV2 + DenseNet121 (best pair)** | **0.918** |
| EfficientNetB0 + DenseNet121 | 0.917 |
| DenseNet121 + ResNet50 | 0.914 |
| EfficientNetB0 + ResNet50 | 0.911 |
| MobileNetV2 + ResNet50 | 0.909 |
| MobileNetV2 + EfficientNetB0 | 0.906 |

### 3. Training settings

One setting changes at a time. The start is batch size 32, learning rate 0.001, 15 epochs, no early stopping. The table shows validation accuracy.

| Setting | Our CNN | DenseNet121 (frozen) |
|---|---|---|
| Start | 0.627 | 0.884 |
| Batch size 16 | 0.618 | 0.878 |
| Batch size 64 | 0.614 | 0.872 |
| Learning rate 0.01 | 0.475 | 0.834 |
| Learning rate 0.0001 | **0.670** | 0.841 |
| 5 epochs | 0.490 | 0.854 |
| 30 epochs | 0.682 | 0.893 |
| 30 epochs with early stopping | **0.691** (stopped at 22) | **0.894** (stopped at 25) |
| 3 blocks | 0.447 | |
| 4 blocks | 0.463 | |

* **Learning rate** matters most. 0.01 is too high for both models.
* **Batch size** makes little difference: at most 1.3 points.
* **More epochs** help, above all for the CNN, which starts from zero.
* **Early stopping** gives the same or better accuracy in fewer epochs.
* **Depth:** five blocks are clearly better than three or four.

![CNN experiments](docs/experiments_cnn.png)
![DenseNet121 experiments](docs/experiments_densenet121.png)

### 4. How much of DenseNet121 to unfreeze?

Every option starts from the same model (0.854) and trains for 5 more epochs.

| Unfrozen part | Learning rate 0.0001 | Learning rate 0.00001 |
|---|---|---|
| Nothing | 0.868 | 0.866 |
| Last 10% of the layers | 0.911 | 0.869 |
| Last 25% | 0.921 | 0.871 |
| **Last 50%** | **0.931** | 0.893 |
| Everything | 0.927 | 0.897 |

![Unfreezing results](docs/unfreezing.png)

Fine-tuning gives the largest gain of all our steps. The last three options at 0.0001 are within one point, so part of that difference may be chance.

### 5. Cross-validation (5 folds, before fine-tuning)

| Model | Accuracy |
|---|---|
| Our CNN | 0.666 ± 0.027 |
| DenseNet121 | 0.870 ± 0.003 |

DenseNet121 is also much more stable: its result hardly depends on the split.

### 6. Enhancement step: multi-scale input

**Why our dataset needs it:** objects range from 49 to 4,103 pixels, and 80% are bigger than 128 pixels. Shrinking large objects loses detail, while enlarging small ones only adds blur. So the network looks at each picture at 128 px **and** 224 px, and we average the two answers.

| Step tested (5-fold cross-validation) | Accuracy | Change |
|---|---|---|
| No extra step | 0.903 | |
| White balance, against the green or blue tint | 0.895 | -0.8 points |
| CLAHE, against low contrast | 0.899 | -0.4 points |
| 224 px only | 0.909 | +0.6 points |
| **Multi-scale (128 + 224 px)** | **0.922** | **+1.9 points** |

| Object size | 128 px | 224 px | Both |
|---|---|---|---|
| Up to 128 px | 0.921 | 0.909 | **0.937** |
| 128 to 224 px | 0.910 | 0.893 | **0.919** |
| 224 to 448 px | 0.892 | 0.915 | **0.920** |
| Over 448 px | 0.898 | 0.912 | **0.917** |

**It also worked on the test set:** accuracy rose from 0.935 to 0.951, and mistakes fell from 194 to 148. That is about a quarter fewer.

Part of any such gain comes from simply averaging two networks. In an earlier test, averaging two 128 px classifiers gained 0.5 points, against 2.0 for multi-scale.

![Multi-scale by object size](docs/multiscale_by_size.png)

### 7. Other things we tried in earlier, smaller tests

* White balance and CLAHE together: -0.9 points for DenseNet121.
* Joining the features of two networks instead of averaging their answers: slightly worse (0.908 against 0.913).

These numbers are in `extra/preliminary_results/`.

## Training curves of the final models

![Final curves](docs/final_curves.png)

The jump in the pretrained models is where fine-tuning starts. After it, training accuracy reaches about 97%, higher than validation accuracy, so there is some overfitting. Early stopping keeps the weights from the best epoch.

## Where it still fails

![Mistakes](docs/mistakes.png)

* Sea cucumbers are taken for scallops in blurry green pictures.
* Some pictures show two objects, such as a diver and a turtle. Only one label counts as correct.

## Limits

* The classifier gives **one label per picture**. Finding several objects needs a detector, see bonus 2.
* Some labels in RUOD are wrong, so no model can reach 100%.
* Settings were chosen on one validation set, so very small differences may be chance.
* The settings were tuned at 128 px and reused at 224 px.

## Bonus work

These two notebooks are separate from the main one, so the results above do not depend on them.

### Bonus 1: how does each model look at a picture? (`DeepDive_Heatmap.ipynb`)

Accuracy says how often a model is right, but not why. We fully trained all five models at their best settings, showed them the same 3,000 test pictures, and used Grad-CAM heatmaps to see **where** each one looked.

| Model | Test accuracy | Parameters | Heat on the object |
|---|---|---|---|
| Our CNN | 0.747 | 1.0 M | 67% |
| MobileNetV2 | 0.891 | 2.4 M | 76% |
| **EfficientNetB0** | 0.938 | 4.2 M | **79%** |
| **DenseNet121** | **0.942** | 7.2 M | 75% |
| ResNet50 | 0.926 | 23.9 M | 72% |

The object fills 53% of the picture on average, so a model that looked everywhere equally would get 53%. This was measured on the 1,898 test pictures with enough background.

![Heat on the object](docs/heat_share.png)
![Pictures where the pretrained models disagree](docs/heatmap_disagree.jpg)

* All five models look at the object more than at the background. Our CNN uses the background the most.
* **EfficientNetB0 is a surprise:** almost as accurate as DenseNet121 with 40% fewer parameters. We tested it in ensembles only while it was frozen (section 2: 0.917 with DenseNet121, against 0.918 for the pair we chose). The next step is to test the fine-tuned version in an ensemble.
* Pictures with two objects cause mistakes. In the second row, DenseNet121 looked at the diver and said "diver", but the label is turtle.
* All five models were right on 1,984 pictures, and all five were wrong on 42.
* **"I'm not sure" rule:** if DenseNet121 answers only when it is at least 92% sure, it answers 88.8% of the pictures, and 97.3% of those answers are right (94.2% without the rule).
* These models were trained again, so their scores differ a little from the main results. MobileNetV2 got 0.891 here and 0.915 there. A new training run alone can change a score by about two points.

![Pictures that all five models got wrong](docs/heatmap_all_wrong.jpg)

A heatmap is a hint, not a proof. Sometimes it is empty and then counts as 0%, so ResNet50's share may be too low.

### Bonus 2: find every object, at two photo sizes (`DeepDive_YOLO_Compare.ipynb`)

Our classifier gives one name per picture. A YOLO11 detector, trained on the full RUOD photos, finds all the objects and draws a box around each one.

**One change that fits our dataset:** YOLO resizes every photo first, and many of our objects then become very small. We trained the same YOLO11s at 640 and at 960 pixels and changed nothing else. Both trained for 15 epochs (71 minutes on two GPUs).

| Class | Objects under 32 px at 640 | Objects under 32 px at 960 |
|---|---|---|
| Scallop | 51% | 20% |
| Fish | 37% | 18% |
| Starfish | 32% | 8% |
| Sea urchin | 26% | 7% |
| All objects | 21% | 8% |

These shares were measured on the 9,800 training photos. Results on the 4,200 test photos:

| | 640 px | 960 px | Change |
|---|---|---|---|
| Precision | 0.840 | 0.835 | -0.005 |
| Recall | 0.768 | 0.777 | +0.009 |
| **mAP50** | 0.840 | **0.847** | +0.006 |
| mAP50-95 | 0.600 | 0.607 | +0.007 |
| Time per photo | **6.5 ms** | 15.4 ms | 2.4 times slower |

![YOLO by object size and class](docs/yolo_scores.png)
![YOLO examples](docs/yolo_examples.jpg)

Yellow = real boxes, green = right, red = wrong, white dashed = missed.

* **960 px helps very little.** It finds 48% of the small objects instead of 45%, and nothing changes for large ones.
* Scallop gains the most (+3.5 points). It is the class with the most small objects.
* **We choose 640 px**, because 0.6 points are not worth 2.4 times the time.
* Each size was trained once, so differences this small may be luck.
* **Some RUOD labels are wrong.** Below, several striped fish are labelled "corals", so YOLO's answer "fish" counts as a mistake.

![Wrong labels in RUOD](docs/yolo_labels.jpg)

mAP should not be compared with our 95.0% accuracy, because finding every object in a photo is a different and harder task.

## Files

| File | What it is |
|---|---|
| `DeepDive_Results.ipynb` | **The project notebook**, with all code and results |
| `DeepDive_Heatmap.ipynb` | Bonus 1: five models side by side, with heatmaps |
| `DeepDive_YOLO_Compare.ipynb` | Bonus 2: finding every object, with YOLO at 640 and 960 pixels |
| `requirements.txt` | Python libraries for the main notebook |
| `docs/` | The charts shown in this README |
| `extra/DeepDive_resumable.ipynb` | A longer version of the main notebook that can continue after a disconnect on Colab |
| `extra/preliminary_results/` | Raw numbers of our earlier, smaller tests |

The files in `extra/preliminary_results/`:

| File | What it holds |
|---|---|
| `contest_single.csv`, `contest_combinations.csv` | First model contest, without EfficientNetB0 |
| `freezing_study.csv` | First unfreezing test, 3 epochs |
| `enhancement_steps.csv` | All enhancement steps, with white balance and CLAHE together |
| `overall_comparison.csv` | Early accuracy, size and speed comparison |
| `baseline_runs/` | First 15-epoch runs of the CNN and MobileNetV2 |

## Run it

1. On Kaggle, create a notebook, choose File → Import Notebook and upload `DeepDive_Results.ipynb`. The bonus notebooks run in the same way.
2. Turn **Internet on** and choose **GPU T4 x2**.
3. Choose Save Version → **Save & Run All**. The dataset (about 3.7 GB) downloads by itself.

## Reference

Fu et al., *Rethinking general underwater object detection: Datasets, challenges, and solutions*, Neurocomputing.
