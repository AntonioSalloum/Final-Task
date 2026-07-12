# Face-Detection-YOLOv5

## Description
This project is a custom face detection and recognition system built on YOLOv5. A YOLOv5 model is fine-tuned to detect a specific person ("Antonio") in images and live video. The pipeline includes a custom PyTorch `Dataset`/`DataLoader` for loading raw face images, an augmentation stage using Albumentations (contrast enhancement, rotation, blur, color/hue shifts, and geometric distortion) to expand and diversify the training set, and a train/validation split via scikit-learn. The trained YOLOv5 weights are then used for real-time detection through a webcam feed.

## Sample Output
```
<PASTE YOUR ACTUAL detect.py CONSOLE OUTPUT HERE, e.g.>
image 1/1 0: 480x640 1 Antonio, 45.2ms
Speed: 1.5ms pre-process, 45.2ms inference, 1.2ms NMS per image at shape (1, 3, 640, 640)
```
*(Replace with real output from a `detect.py` run — I don't have this from your files.)*

## Requirements
* Python 3.9 or above
* torch
* opencv-python
* scikit-learn
* albumentations
* pyyaml
* YOLOv5 dependencies (cloned separately from [ultralytics/yolov5](https://github.com/ultralytics/yolov5), or auto-downloaded via `torch.hub.load`)

*(Your uploaded `Requirements.txt` was empty — worth running `pip freeze > requirements.txt` in your working environment to lock exact versions.)*

## How To Run

**Dataset Preparation**
* Organize your dataset to match `c_dataset.yaml`:
  ```
  dataset/
    images/train/
    images/val/
  ```
* Update the `path` field in `c_dataset.yaml` if your folder location differs.

**Data Augmentation**
* Run the augmentation pipeline on your raw images: `python recognition.py`
* This applies CLAHE, brightness/contrast adjustment, rotation, grayscale conversion, blur, horizontal flip, hue/saturation shift, and distortion transforms to build a more robust training set.

**Training**
* Train YOLOv5 on the custom dataset using the Ultralytics training script:
  `python train.py --data c_dataset.yaml --weights yolov5s.pt --img 640 --epochs <N>`
* Trained weights are saved to `runs/train/expN/weights/best.pt`.

**Detection (Webcam)**
* Run real-time detection using the trained weights:
  `python detect.py --weights runs/train/exp3/weights/best.pt --source 0 --conf 0.5 --img 640 --view-img`

## Topics Learned
* YOLOv5 custom object detection and transfer learning
* Data augmentation with Albumentations (CLAHE, distortion, color-space transforms)
* Custom PyTorch `Dataset` and `DataLoader` implementation
* Train/validation splitting with `train_test_split`
* YOLO dataset configuration via `.yaml` files
* Real-time webcam inference with YOLOv5

## Problems Faced
* <FILL IN — e.g. dataset size/class imbalance, false positives, lighting conditions, webcam FPS/latency, etc.>

*(I don't have details on what actually went wrong during development — fill this in with your real experience, same as your other project READMEs.)*
