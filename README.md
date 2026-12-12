# Indian Traffic Analysis & Detection System

An end to end computer vision project built using **Python, YOLOv8, PyTorch, OpenCV and Streamlit** to analyse Indian road traffic images.

The project explores how multiple object detection models can work together to identify road users, vehicles and rider safety related objects. It covers dataset preparation, model fine tuning, evaluation, bounding box analysis, model integration and deployment through an interactive dashboard.

I developed this project as an independent learning exercise to gain practical experience with deep learning and computer vision.

---

## 1. Project Overview

The system uses three YOLO-based models to analyse a traffic image:

| Model | Detection task | Training approach |

| Rider Safety Model | Riders, helmets, non-helmets, non-riders and number plates | Fine-tuned YOLOv8n |
| Vehicle Detection Model | Motorcycles and cars | Fine-tuned YOLOv8n |
| Person Detection Model | Individual people | Pretrained YOLOv8n (COCO) |

The detections from all three models are collected by an integration pipeline, which generates object counts, an annotated image and a JSON report.

### Key capabilities

- Rider and helmet-related object detection.
- Motorcycle and car detection.
- Individual person detection.
- Multiple-model inference on the same image.
- Bounding-box visualisation and IoU-based spatial analysis experiments.
- Combined traffic detection reports in JSON format.
- Interactive Streamlit dashboard for image analysis.

---

The project uses separate specialised models instead of training a single model for every detection class.

### Processing workflow

1. A traffic image is uploaded through the Streamlit application.
2. The rider-safety model identifies riders, helmets, non-helmets, non-riders and number plates.
3. The vehicle model detects motorcycles and cars.
4. The pretrained person model detects individual people.
5. The integration pipeline collects the outputs from all three models.
6. Detection counts and bounding boxes are processed into a structured report.
7. The application displays the annotated image and analysis results.

---

## 2. Dataset Preparation

Dataset preparation was an important part of this project because the two fine tuned models used different datasets and annotation formats.

### Rider Safety Dataset

Source: [Roboflow Universe – Helmet and Number Plate Detection](https://universe.roboflow.com/label-bq9bf/helmet-and-number-plate-tpxed/dataset/3)

The dataset contained object annotations for five classes:

- Helmet
- Non-helmet
- Non_rider
- Rider
- licence_plate

The dataset was organised into training, validation and testing splits.

| Split | Images |
|---|---:|
| Training | 7,707 |
| Validation | 750 |
| Testing | 354 |

The original annotations included polygon based labels. These were converted into enclosing rectangular bounding boxes for compatibility with the YOLO detection format.

The processed dataset was maintained separately from the raw dataset to preserve the original annotations.

### Vehicle Detection Dataset

Dataset: Fine Grained Vehicle Detection (FGVD).

The original dataset contained several fine-grained vehicle categories with Pascal VOC XML annotations.

The following categories were grouped into two broader detection classes:

- Motorcycle and scooter categories → Motorcycle
- Different car categories → Car

The XML annotations were converted into YOLO format labels, and the processed dataset was organised into training, validation and testing directories.

Final classes:

- Motorcycle
- Car

The original dataset and processed datasets are not included in this repository. Refer to the dataset sources and prepare the data locally before reproducing training.

---

## 4. Model Development

### Model 1 – Rider Safety Detection

- Architecture: YOLOv8 Nano
- Approach: Transfer learning / fine-tuning
- Dataset: Helmet and Number Plate Detection
- Classes: 5
- Training duration: 13 epochs

The model was trained to identify riders, helmets, non-helmets, non-riders and number plates.

The training was stopped at 13 epochs, so this checkpoint should
