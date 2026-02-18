# FMCL: Feature-Map Contrast Learning Framework

## Overview
This repository contains the official implementation of the FMCL framework for transformer-based brain tumor classification using MRI.

## Dataset
Download the dataset from:
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Place dataset under:
data/raw/

Run:
python split_dataset.py

## Training
python train.py

## Evaluation
python evaluate.py

## Environment
Python 3.10
PyTorch 2.x
CUDA 11.x (if GPU used)

Random Seed: 42
