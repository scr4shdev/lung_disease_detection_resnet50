# NIH Chest X-ray 14 Multi-Label Classification

This project implements a deep learning solution for multi-label classification of chest X-rays based on the NIH Chest X-ray 14 dataset, inspired by the original research paper.

## 📋 Original Research

This implementation is based on the groundbreaking work:

**"ChestX-ray14: Hospital-scale Chest X-ray Database and Benchmarks for Weakly-Supervised Classification and Localization of Common Thorax Diseases"**

- **Authors**: Xiaosong Wang, Yifan Peng, Le Lu, Zhiyong Lu, Mohammadhadi Bagheri, Ronald M. Summers
- **Institution**: National Institutes of Health Clinical Center
- **Paper Link**: [https://arxiv.org/abs/1705.02315](https://arxiv.org/abs/1705.02315)
- **Published**: CVPR 2017

I acknowledge and credit the NIH team for their pioneering work in creating this large-scale chest X-ray dataset and establishing benchmarks for thoracic disease classification.

## 🎯 Overview

This project implements a ResNet-50 based multi-label classifier capable of detecting 14 different thoracic pathologies from chest X-ray images:

1. **Atelectasis** - Lung collapse
2. **Cardiomegaly** - Enlarged heart
3. **Consolidation** - Lung tissue filled with liquid
4. **Edema** - Fluid accumulation
5. **Effusion** - Fluid in pleural space
6. **Emphysema** - Lung tissue damage
7. **Fibrosis** - Lung scarring
8. **Hernia** - Organ displacement
9. **Infiltration** - Abnormal substances in lungs
10. **Mass** - Abnormal tissue growth
11. **Nodule** - Small rounded growth
12. **Pleural Thickening** - Thickened pleural lining
13. **Pneumonia** - Lung infection
14. **Pneumothorax** - Collapsed lung

## 🚀 Key Features

- **Multi-label Classification**: Simultaneous prediction of multiple pathologies
- **Advanced Data Augmentation**: Robust training with various image transformations
- **Weighted Loss Function**: Custom WeightedCEL to handle class imbalance
- **Threshold Optimization**: Automatic threshold tuning for optimal F1 scores
- **Efficient Training**: Optimized batch processing and evaluation schedules
- **Comprehensive Metrics**: Detailed performance analysis with micro/macro F1 scores
- **Model Persistence**: Save and resume training functionality

## 📁 Project Structure

```
project/
├── data/                           # Dataset directory
│   ├── images-224/
│   │   └── images-224/            # 224x224 resized X-ray images
│   ├── Data_Entry_2017.csv        # Patient metadata
│   ├── BBox_List_2017_Official_NIH.csv  # Bounding box annotations
│   ├── train_val_list_NIH.txt     # Training/validation split
│   └── test_list_NIH.txt          # Test set images
├── model/
│   └── train.py                   # Main training script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 📥 Dataset Download

**Important**: You need to download the NIH Chest X-ray 14 dataset to run this project.

1. **Download the dataset** from Kaggle:

   - **Dataset URL**: [https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized](https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized)

2. **Extract and organize** the downloaded files in the following structure:

   ```
   data/
   ├── images-224/
   │   └── images-224/              # All X-ray images (224x224 PNG files)
   ├── Data_Entry_2017.csv          # Patient metadata and labels
   ├── BBox_List_2017_Official_NIH.csv  # Bounding box annotations
   ├── train_val_list_NIH.txt       # Training/validation image list
   └── test_list_NIH.txt            # Test image list
   ```

3. **Verify the setup**: Make sure you have approximately 112,120 images in the `data/images-224/images-224/` directory.

## ⚙️ Installation

1. **Clone or download** this repository
2. **Create and run a virtual environment**:
   ```bash
    python3 -m venv venv
    # On Windows
    venv\Scripts\activate
    # On Linux
    source venv/bin/activate
   ```
3. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Download the dataset** as described above
5. **Ensure CUDA availability** for GPU training (recommended)

## 🖥️ Usage

### Quick Start Training Guide

#### Step 1: Basic Training (Initial 50 epochs)

Navigate to the model directory and start training:

```bash
cd model
python train.py
```

This will train the model for 50 epochs with learning rate `1e-4`.

#### Step 2: Continue Training (Additional 50 epochs)

For optimal performance, continue training with a lower learning rate:

```python
# The script automatically calls this at the end
model = load_and_train(
    model_path="resnet50_nih_best.pth",
    additional_epochs=50,
    learning_rate=1e-5,
    reset_scheduler=True
)
```

#### Complete Training Process

The full training process follows this schedule:

1. **Epochs 1-50**: Learning rate `1e-4` (initial training)
2. **Epochs 51-100**: Learning rate `1e-5` (fine-tuning)

This two-stage approach achieves the reported Micro F1 score of **0.837**.

### Pre-trained Model Available

**🎁 This repository includes a pre-trained model** that has been trained for the full 100 epochs using the exact schedule described above:

- **First 50 epochs**: Learning rate `1e-4`
- **Next 50 epochs**: Learning rate `1e-5`
- **Performance**: Micro F1 = 0.837, Macro F1 = 0.325

You can use this model directly for inference or as a starting point for further experimentation.

### Training Features

The training script includes several advanced features:

- **Automatic Model Saving**: Best model saved as `resnet50_nih_best.pth`
- **Threshold Optimization**: Tests multiple thresholds (0.3 to 0.7) to find optimal F1 scores
- **Two-Stage Learning**: Automatic transition from initial training to fine-tuning
- **Evaluation Scheduling**:
  - Basic validation every 5 epochs
  - Detailed metrics every 10 epochs
  - Threshold testing every 20 epochs
- **Learning Rate Scheduling**: Automatic reduction on validation loss plateau

### Custom Training Options

For custom training configurations:

```python
# Train from scratch with custom parameters
model = load_and_train(
    model_path="resnet50_nih_best.pth",
    additional_epochs=25,
    learning_rate=5e-6,
    reset_scheduler=True
)
```

## 📊 Model Architecture

- **Base Model**: ResNet-50 (pretrained on ImageNet)
- **Input Size**: 224×224×3 (grayscale converted to RGB)
- **Output**: 14-dimensional vector (sigmoid activation)
- **Loss Function**: Weighted Cross-Entropy Loss with class balancing
- **Optimizer**: AdamW with weight decay
- **Learning Rate**: 1e-4 (initial) with plateau-based scheduling

## 🔧 Key Components

### Data Preprocessing

- **Grayscale to RGB**: Convert single-channel X-rays to 3-channel input
- **Augmentation**: Random crops, flips, rotation, and color jitter for training
- **Normalization**: ImageNet statistics for pretrained model compatibility

### Custom Loss Function

```python
class WeightedCEL(nn.Module):
    """Weighted Cross-Entropy Loss for imbalanced multi-label classification"""
```

### Threshold Optimization

- **Multiple Thresholds**: Tests 9 different thresholds (0.3-0.7)
- **Metrics**: Optimizes for both micro-F1 and macro-F1 scores
- **Automatic Selection**: Finds best threshold based on validation performance

### Performance Metrics

- **Per-class F1 scores**: Individual performance for each pathology
- **Micro F1**: Overall performance across all samples
- **Macro F1**: Average performance across all classes
- **Classification Report**: Detailed precision, recall, and F1 metrics

## 🎯 Expected Results

The model achieves strong performance with extended training:

- **Micro F1 Score**: **0.837** (achieved with 100 epochs and optimal threshold)
- **Macro F1 Score**: **0.325** (limited by rare disease classes)
- **Training Time**: ~2-3 hours on modern GPU for 50 epochs, ~4-5 hours for 100 epochs

### Performance Analysis

The significant difference between Micro and Macro F1 scores reflects the inherent **class imbalance** in the NIH dataset:

- **High Micro F1 (0.837)**: Indicates excellent overall performance across all samples
- **Lower Macro F1 (0.325)**: Reflects challenges with rare pathologies that have very few training examples

**Common pathologies** (like Atelectasis, Cardiomegaly, Effusion) achieve F1 scores above 0.6, while **rare conditions** (like Hernia, Pneumothorax) often score below 0.2 due to limited training data. This is a well-known challenge in medical imaging datasets where disease prevalence mirrors real-world clinical distributions.

## 📈 Training Tips

1. **Extended Training**: For optimal results, train for 100 epochs to achieve Micro F1 of 0.837
2. **GPU Memory**: Use batch size 128 on GPUs with 8GB+ VRAM
3. **Training Time**: Allow 4-5 hours for full 100-epoch training for best performance
4. **Threshold Tuning**: The optimal threshold often differs from the default 0.5
5. **Class Imbalance**: Some pathologies are very rare; Macro F1 will be lower due to limited samples
6. **Validation**: Use the smaller validation subset for faster iteration during development
7. **Learning Rate**: Consider lower learning rates (1e-5) for continued training after initial convergence

## 🔄 Output Files

The training script generates several output files:

- `resnet50_nih_best.pth`: Best model based on validation loss
- `resnet50_nih_final.pth`: Final model after all epochs
- `threshold_optimization_results.pkl`: Detailed threshold analysis results
- `resnet50_nih_continued_best.pth`: Best model from continued training (if used)

## 🤝 Contributing

This implementation serves as a foundation for chest X-ray analysis research. Potential improvements include:

- **Advanced Architectures**: Vision Transformers, EfficientNets
- **Ensemble Methods**: Combining multiple models
- **Attention Mechanisms**: Visualizing important regions
- **Few-shot Learning**: Better handling of rare pathologies
- **Multi-task Learning**: Joint classification and localization

## 📄 License

This implementation is provided for research and educational purposes. Please cite the original NIH paper when using this code:

```bibtex
@inproceedings{wang2017chestx,
  title={ChestX-ray14: Hospital-scale Chest X-ray Database and Benchmarks for Weakly-Supervised Classification and Localization of Common Thorax Diseases},
  author={Wang, Xiaosong and Peng, Yifan and Lu, Le and Lu, Zhiyong and Bagheri, Mohammadhadi and Summers, Ronald M},
  booktitle={Proceedings of the IEEE conference on computer vision and pattern recognition},
  pages={2097--2106},
  year={2017}
}
```

## ⚠️ Medical Disclaimer

This implementation is for research and educational purposes only. The predictions should not be used for actual medical diagnosis without proper validation and oversight from qualified healthcare professionals. Always consult with medical experts for clinical applications.

## 🆘 Troubleshooting

### Common Issues:

1. **CUDA Out of Memory**: Reduce batch size in DataLoader
2. **Missing Dataset**: Ensure all CSV files and images are in the correct `data/` structure
3. **Slow Training**: Verify GPU availability and increase `num_workers` if CPU allows
4. **Poor Performance**: Check data preprocessing and consider adjusting learning rate or training epochs

### Performance Monitoring:

- Monitor GPU usage with `nvidia-smi`
- Check training/validation loss curves for overfitting
- Verify data loading efficiency (should be GPU-bound, not I/O-bound)

---

**Acknowledgments**: Special thanks to the NIH Clinical Center team for creating and sharing this invaluable dataset with the research community.
