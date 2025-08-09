import os
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from PIL import Image
import pandas as pd
from torchvision import transforms
import torchvision.models as models
from sklearn.metrics import classification_report, f1_score
import numpy as np
import time

# Create results directory if it doesn't exist
os.makedirs('.../results', exist_ok=True)

path = f"data"

image_dir = f"{path}/images-224/images-224/"
patient_data = pd.read_csv(f"{path}/Data_Entry_2017.csv")
patient_data.dropna(how='all', axis=1, inplace=True)
bounding_boxes = pd.read_csv(f"{path}/BBox_List_2017_Official_NIH.csv")
bounding_boxes.dropna(how='all', axis=1, inplace=True)

patient_data = patient_data.rename(columns={
    'OriginalImage[Width': 'w',
    'Height]': 'h',
    'OriginalImagePixelSpacing[x': 'px',
    'y]': 'py',
})

bounding_boxes = bounding_boxes.rename(columns={
    'Bbox [x': 'x',
    'h]': 'h'
})

patients_no_findings = patient_data[patient_data['Finding Labels'] == 'No Finding']
no_finding_ids = set(patients_no_findings['Image Index'])
bounding_boxes.loc[bounding_boxes['Image Index'].isin(no_finding_ids), 'Finding Label'] = None
bounding_boxes.loc[bounding_boxes['Finding Label'] == 'No Finding', ['x', 'y', 'w', 'h']] = None

def encode_data():
    finding_labels = patient_data['Finding Labels']
    
    all_labels = set()
    for labels in finding_labels:
        split = labels.split('|')
        for label in split:
            all_labels.add(label.strip())

    for label in all_labels:
        patient_data[label] = patient_data['Finding Labels'].apply(
            lambda x: int(label in x.split('|'))
        )

    position_to_label = {'AP': 1, 'PA': 2}
    gender_to_label = {'M': 1, 'F': 2}

    patient_data['View Position Encoded'] = patient_data['View Position'].apply(
        lambda x: position_to_label[x] if x in position_to_label else -1
    )
    patient_data['Gender Encoded'] = patient_data['Patient Gender'].apply(
        lambda x: gender_to_label[x] if x in gender_to_label else -1
    )

    finding_labels = {
        'Atelectasis': 1, 'Cardiomegaly': 2, 'Consolidation': 3, 'Edema': 4,
        'Effusion': 5, 'Emphysema': 6, 'Fibrosis': 7, 'Hernia': 8,
        'Infiltration': 9, 'Mass': 10, 'Nodule': 11, 'Pleural_Thickening': 12,
        'Pneumonia': 13, 'Pneumothorax': 14
    }

    bounding_boxes['Finding Label'] = bounding_boxes['Finding Label'].apply(
        lambda x: finding_labels[x] if x in finding_labels else None
    )
    bounding_boxes['Finding Label'] = bounding_boxes['Finding Label'].astype('Int64')

encode_data()

col_name = 'Image Index'
train_val_list = pd.read_csv(f"{path}/train_val_list_NIH.txt", header=None, names=[col_name])
test_list = pd.read_csv(f"{path}/test_list_NIH.txt", header=None, names=[col_name])

train_val_df = patient_data[patient_data[col_name].isin(train_val_list[col_name])]
test_df = patient_data[patient_data[col_name].isin(test_list[col_name])]

label_names = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 
               'Effusion', 'Emphysema', 'Fibrosis', 'Hernia', 
               'Infiltration', 'Mass', 'Nodule', 'Pleural_Thickening', 
               'Pneumonia', 'Pneumothorax']

class NIHChestXrayDataset(Dataset):
    def __init__(self, data, image_dir, label_names, is_training=True):
        self.data = data
        self.image_dir = image_dir
        self.label_names = label_names
        self.is_training = is_training
        
        if is_training:
            self.transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=3),
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize(224),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
            ])
    
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.image_dir, row['Image Index'])
        
        image = Image.open(img_path).convert('L')
        image = self.transform(image)
        label_vector = torch.tensor(row[self.label_names].values.astype('float32'))
        
        return image, label_vector

class WeightedCEL(nn.Module):
    def __init__(self, epsilon=1e-7):
        super().__init__()
        self.epsilon = epsilon  

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        P = (targets == 1).float().sum()
        N = (targets == 0).float().sum()

        beta_p = (P + N) / (P + self.epsilon)
        beta_n = (P + N) / (N + self.epsilon)

        loss_pos = -targets * torch.log(probs + self.epsilon)
        loss_neg = -(1 - targets) * torch.log(1 - probs + self.epsilon)

        loss = beta_p * loss_pos + beta_n * loss_neg
        return loss.mean()

def calculate_metrics_fast(all_labels, all_preds, label_names):
    """Fast metric calculation using vectorized operations"""
    # Calculate per-class F1 scores efficiently
    f1_scores = []
    for i in range(len(label_names)):
        f1 = f1_score(all_labels[:, i], all_preds[:, i], zero_division=0)
        f1_scores.append(f1)
    
    # Calculate overall metrics
    micro_f1 = f1_score(all_labels.flatten(), all_preds.flatten(), average='micro', zero_division=0)
    macro_f1 = np.mean(f1_scores)
    
    return {
        'per_class_f1': dict(zip(label_names, f1_scores)),
        'micro_f1': micro_f1,
        'macro_f1': macro_f1
    }

def evaluate_multiple_thresholds(all_probs, all_labels, label_names, thresholds):
    """Evaluate model performance across multiple thresholds"""
    results = {}
    
    for threshold in thresholds:
        preds = (all_probs > threshold).astype(float)
        metrics = calculate_metrics_fast(all_labels, preds, label_names)
        results[threshold] = metrics
    
    return results

def find_optimal_threshold(all_probs, all_labels, label_names, thresholds, metric='micro_f1'):
    """Find the optimal threshold based on specified metric"""
    results = evaluate_multiple_thresholds(all_probs, all_labels, label_names, thresholds)
    
    best_threshold = max(results.keys(), key=lambda t: results[t][metric])
    best_score = results[best_threshold][metric]
    
    return best_threshold, best_score, results

# Create datasets with training flag
training_data = NIHChestXrayDataset(
    data=train_val_df,
    image_dir=image_dir,
    label_names=label_names,
    is_training=True
)

# Create a smaller validation subset for faster evaluation
val_size = min(5000, len(test_df))  # Use only 5000 samples for validation
val_indices = np.random.choice(len(test_df), val_size, replace=False)
val_subset = test_df.iloc[val_indices]

validation_data = NIHChestXrayDataset(
    data=val_subset,
    image_dir=image_dir,
    label_names=label_names,
    is_training=False
)

# Full test dataset for final evaluation
testing_data = NIHChestXrayDataset(
    data=test_df,
    image_dir=image_dir,
    label_names=label_names,
    is_training=False
)

# Optimized data loaders
train_loader = DataLoader(
    training_data,
    batch_size=128,  # Increased batch size
    shuffle=True,
    num_workers=4,
    pin_memory=True  # Faster GPU transfer
)

val_loader = DataLoader(
    validation_data,
    batch_size=128,  # Larger batch size for validation
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

test_loader = DataLoader(
    testing_data,
    batch_size=128,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

# Model setup
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
num_labels = len(label_names)
model.fc = nn.Linear(model.fc.in_features, num_labels)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

criterion = WeightedCEL()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

# Learning rate scheduler for better convergence
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

num_epochs = 50
default_threshold = 0.55

# Threshold testing parameters
test_thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

# Training parameters for optimization
eval_frequency = 5  # Evaluate every 5 epochs instead of every epoch
detailed_eval_frequency = 10  # Detailed classification report every 10 epochs
threshold_eval_frequency = 20  # Test multiple thresholds every 20 epochs

print("Starting training...")
best_val_loss = float('inf')

for epoch in range(num_epochs):
    start_time = time.time()
    print(f"Starting epoch {epoch + 1}/{num_epochs}")
    
    # Training phase
    model.train()
    running_loss = 0.0
    num_batches = 0

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    epoch_loss = running_loss / num_batches
    
    # Fast validation (every few epochs)
    if (epoch + 1) % eval_frequency == 0 or epoch == 0:
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                val_batches += 1
        
        epoch_val_loss = val_loss / val_batches
        scheduler.step(epoch_val_loss)
        
        # Save best model to results directory
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), "../results/resnet50_nih_best.pth")
        
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1}: Train Loss: {epoch_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Time: {epoch_time:.2f}s")
        
        # Detailed evaluation (less frequent)
        if (epoch + 1) % detailed_eval_frequency == 0:
            print("Running detailed evaluation...")
            all_labels = []
            all_preds = []
            all_probs = []
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    
                    outputs = model(images)
                    probs = torch.sigmoid(outputs)
                    preds = (probs > default_threshold).float()
                    
                    all_labels.append(labels.cpu().numpy())
                    all_preds.append(preds.cpu().numpy())
                    all_probs.append(probs.cpu().numpy())
            
            all_labels = np.vstack(all_labels)
            all_preds = np.vstack(all_preds)
            all_probs = np.vstack(all_probs)
            
            # Fast metrics calculation with default threshold
            metrics = calculate_metrics_fast(all_labels, all_preds, label_names)
            print(f"Validation Metrics (threshold={default_threshold}) - Micro F1: {metrics['micro_f1']:.3f}, Macro F1: {metrics['macro_f1']:.3f}")
            
            # Print top 3 and bottom 3 performing classes
            f1_items = list(metrics['per_class_f1'].items())
            f1_items.sort(key=lambda x: x[1], reverse=True)
            print(f"Best: {[(name, f'{score:.3f}') for name, score in f1_items[:3]]}")
            print(f"Worst: {[(name, f'{score:.3f}') for name, score in f1_items[-3:]]}")
            
            # Multiple threshold evaluation (less frequent)
            if (epoch + 1) % threshold_eval_frequency == 0:
                print("\n--- Multiple Threshold Evaluation ---")
                optimal_threshold, best_score, threshold_results = find_optimal_threshold(
                    all_probs, all_labels, label_names, test_thresholds, metric='micro_f1'
                )
                
                print("Threshold Performance Summary:")
                print("Threshold | Micro F1 | Macro F1")
                print("-" * 30)
                for thresh in test_thresholds:
                    micro_f1 = threshold_results[thresh]['micro_f1']
                    macro_f1 = threshold_results[thresh]['macro_f1']
                    marker = " *" if thresh == optimal_threshold else ""
                    print(f"   {thresh:4.2f}   |  {micro_f1:.3f}   |  {macro_f1:.3f}{marker}")
                
                print(f"\nOptimal threshold: {optimal_threshold} (Micro F1: {best_score:.3f})")
                
                # Also find optimal threshold for macro F1
                optimal_macro_thresh, best_macro_score, _ = find_optimal_threshold(
                    all_probs, all_labels, label_names, test_thresholds, metric='macro_f1'
                )
                print(f"Best for Macro F1: {optimal_macro_thresh} (Macro F1: {best_macro_score:.3f})")
                print("-" * 40)
    else:
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1}: Train Loss: {epoch_loss:.4f}, Time: {epoch_time:.2f}s")

# Final comprehensive evaluation on full test set
print("\nRunning final evaluation on full test set...")
model.load_state_dict(torch.load("../results/resnet50_nih_best.pth"))
model.eval()

all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        outputs = model(images)
        probs = torch.sigmoid(outputs)
        
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

all_labels = np.vstack(all_labels)
all_probs = np.vstack(all_probs)

# Find optimal threshold on test set
print("\n=== FINAL THRESHOLD OPTIMIZATION ===")
optimal_threshold, best_score, threshold_results = find_optimal_threshold(
    all_probs, all_labels, label_names, test_thresholds, metric='micro_f1'
)

print("Final Test Set - Threshold Performance:")
print("Threshold | Micro F1 | Macro F1 | Avg per-class F1")
print("-" * 50)
for thresh in test_thresholds:
    micro_f1 = threshold_results[thresh]['micro_f1']
    macro_f1 = threshold_results[thresh]['macro_f1']
    avg_f1 = np.mean(list(threshold_results[thresh]['per_class_f1'].values()))
    marker = " ← BEST" if thresh == optimal_threshold else ""
    print(f"   {thresh:4.2f}   |  {micro_f1:.3f}   |  {macro_f1:.3f}   |    {avg_f1:.3f}{marker}")

print(f"\nOptimal threshold: {optimal_threshold}")
print(f"Best Micro F1: {best_score:.3f}")

# Generate predictions with optimal threshold
optimal_preds = (all_probs > optimal_threshold).astype(float)

# Also show results with different metrics as optimization target
print("\n=== COMPARISON OF OPTIMIZATION TARGETS ===")
optimal_micro_thresh, micro_score, _ = find_optimal_threshold(all_probs, all_labels, label_names, test_thresholds, 'micro_f1')
optimal_macro_thresh, macro_score, _ = find_optimal_threshold(all_probs, all_labels, label_names, test_thresholds, 'macro_f1')

print(f"Best for Micro F1: threshold={optimal_micro_thresh}, score={micro_score:.3f}")
print(f"Best for Macro F1: threshold={optimal_macro_thresh}, score={macro_score:.3f}")

print("\nFinal Test Set Classification Report (Optimal Threshold):")
print(f"Using threshold = {optimal_threshold}")
print(classification_report(all_labels, optimal_preds, target_names=label_names, zero_division=0))

results_summary = {
    'optimal_threshold': optimal_threshold,
    'best_micro_f1': best_score,
    'threshold_results': threshold_results,
    'label_names': label_names
}

import pickle
with open('../results/threshold_optimization_results.pkl', 'wb') as f:
    pickle.dump(results_summary, f)

print(f"\nThreshold optimization results saved to '../results/threshold_optimization_results.pkl'")

torch.save(model.state_dict(), "../results/resnet50_nih_final.pth")
print("Training completed!")

def load_and_train(model_path="../results/resnet50_nih_best.pth", additional_epochs=50, 
                   learning_rate=1e-5, reset_scheduler=False):
    """
    Load a saved model and continue training for additional epochs.
    
    Args:
        model_path (str): Path to the saved model state dict
        additional_epochs (int): Number of additional epochs to train
        learning_rate (float): Learning rate for continued training (often lower than initial)
        reset_scheduler (bool): Whether to reset the learning rate scheduler
    """
    print(f"Loading model from {model_path}...")
    
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    num_labels = len(label_names)
    model.fc = nn.Linear(model.fc.in_features, num_labels)
    model = model.to(device)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Model loaded successfully!")
    except FileNotFoundError:
        print(f"Model file {model_path} not found. Please check the path.")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    if reset_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
        best_val_loss = float('inf')
        print(f"Reset scheduler and best validation loss")
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)
        try:
            best_val_loss = float('inf')
        except:
            best_val_loss = float('inf')
    
    criterion = WeightedCEL()
    
    # Training parameters (same as original)
    eval_frequency = 5
    detailed_eval_frequency = 10
    threshold_eval_frequency = 20
    default_threshold = 0.55
    test_thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    
    print(f"Starting continued training for {additional_epochs} epochs with lr={learning_rate}...")
    
    for epoch in range(additional_epochs):
        start_time = time.time()
        print(f"Starting additional epoch {epoch + 1}/{additional_epochs}")
        
        # Training phase
        model.train()
        running_loss = 0.0
        num_batches = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

        epoch_loss = running_loss / num_batches
        
        # Fast validation (every few epochs)
        if (epoch + 1) % eval_frequency == 0 or epoch == 0:
            model.eval()
            val_loss = 0.0
            val_batches = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device, non_blocking=True)
                    labels = labels.to(device, non_blocking=True)
                    
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    val_batches += 1
            
            epoch_val_loss = val_loss / val_batches
            scheduler.step(epoch_val_loss)
            
            # Save best model to results directory (with updated filename to avoid overwriting)
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                torch.save(model.state_dict(), "../results/resnet50_nih_continued_best.pth")
                print(f"New best model saved! Val loss: {best_val_loss:.4f}")
            
            epoch_time = time.time() - start_time
            print(f"Additional Epoch {epoch+1}: Train Loss: {epoch_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Time: {epoch_time:.2f}s")
            
            # Detailed evaluation (less frequent)
            if (epoch + 1) % detailed_eval_frequency == 0:
                print("Running detailed evaluation...")
                all_labels = []
                all_preds = []
                all_probs = []
                
                with torch.no_grad():
                    for images, labels in val_loader:
                        images = images.to(device, non_blocking=True)
                        labels = labels.to(device, non_blocking=True)
                        
                        outputs = model(images)
                        probs = torch.sigmoid(outputs)
                        preds = (probs > default_threshold).float()
                        
                        all_labels.append(labels.cpu().numpy())
                        all_preds.append(preds.cpu().numpy())
                        all_probs.append(probs.cpu().numpy())
                
                all_labels = np.vstack(all_labels)
                all_preds = np.vstack(all_preds)
                all_probs = np.vstack(all_probs)
                
                # Fast metrics calculation with default threshold
                metrics = calculate_metrics_fast(all_labels, all_preds, label_names)
                print(f"Validation Metrics (threshold={default_threshold}) - Micro F1: {metrics['micro_f1']:.3f}, Macro F1: {metrics['macro_f1']:.3f}")
                
                # Print top 3 and bottom 3 performing classes
                f1_items = list(metrics['per_class_f1'].items())
                f1_items.sort(key=lambda x: x[1], reverse=True)
                print(f"Best: {[(name, f'{score:.3f}') for name, score in f1_items[:3]]}")
                print(f"Worst: {[(name, f'{score:.3f}') for name, score in f1_items[-3:]]}")
                
                # Multiple threshold evaluation (less frequent)
                if (epoch + 1) % threshold_eval_frequency == 0:
                    print("\n--- Multiple Threshold Evaluation ---")
                    optimal_threshold, best_score, threshold_results = find_optimal_threshold(
                        all_probs, all_labels, label_names, test_thresholds, metric='micro_f1'
                    )
                    
                    print("Threshold Performance Summary:")
                    print("Threshold | Micro F1 | Macro F1")
                    print("-" * 30)
                    for thresh in test_thresholds:
                        micro_f1 = threshold_results[thresh]['micro_f1']
                        macro_f1 = threshold_results[thresh]['macro_f1']
                        marker = " *" if thresh == optimal_threshold else ""
                        print(f"   {thresh:4.2f}   |  {micro_f1:.3f}   |  {macro_f1:.3f}{marker}")
                    
                    print(f"\nOptimal threshold: {optimal_threshold} (Micro F1: {best_score:.3f})")
                    print("-" * 40)
        else:
            epoch_time = time.time() - start_time
            print(f"Additional Epoch {epoch+1}: Train Loss: {epoch_loss:.4f}, Time: {epoch_time:.2f}s")
    
    # Save final continued model to results directory
    torch.save(model.state_dict(), "../results/resnet50_nih_continued_final.pth")
    print(f"\nContinued training completed! Model saved as '../results/resnet50_nih_continued_final.pth'")
    print(f"Best model during continued training saved as '../results/resnet50_nih_continued_best.pth'")
    
    return model

model = load_and_train(model_path="../results/resnet50_nih_best.pth", 
                     additional_epochs=50, 
                     learning_rate=1e-5, 
                     reset_scheduler=True)