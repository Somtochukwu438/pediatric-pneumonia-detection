# Deep Learning for Pediatric Pneumonia Detection

**Author:** Somtochukwu Augustus Nwanno | Computer Science, Fisk University

## Project Overview
An end-to-end clinical deep learning system that detects pneumonia from 
pediatric chest X-rays using PyTorch and ResNet50 transfer learning.

## Final Results
| Metric | Score |
|---|---|
| Overall Accuracy | 92% |
| Pneumonia Recall | 96% |
| Normal Recall | 85% |
| ROC-AUC | 0.9658 |

## Model Architecture
- Baseline: Custom CNN (74.20% accuracy)
- Final: ResNet50 with partial fine-tuning + data augmentation (92% accuracy)

## Key Files
- `main.ipynb` — Full development notebook with all 13 sections
- `resnet50_pneumonia_production_final.pth` — Production model weights (not tracked)

## Requirements
- Python 3.13
- PyTorch (MPS backend for Apple M2)
- torchvision
- scikit-learn
- seaborn
- matplotlib

## Dataset
Kaggle Chest X-Ray Images (Pneumonia) — 5,216 labeled pediatric X-rays  
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

## How to Run
1. Download the dataset and place in `chest_xray/` folder
2. Open `main.ipynb` in VS Code
3. Run all cells in order