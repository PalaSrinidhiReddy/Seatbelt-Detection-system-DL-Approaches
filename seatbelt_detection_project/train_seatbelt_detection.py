import cv2
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration class for easy parameter tuning"""
    
    # Data paths (update these with your actual paths)
    DATA_DIR = './data'
    WITH_SEATBELT_DIR = os.path.join(DATA_DIR, 'with_seatbelt')
    WITHOUT_SEATBELT_DIR = os.path.join(DATA_DIR, 'without_seatbelt')
    
    # Save directories
    MODEL_DIR = './models'
    OUTPUT_DIR = './outputs'
    
    # Training parameters
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 50
    IMAGE_SIZE = 416
    
    # Segmentation parameters
    USE_SEGMENTATION = True
    USE_ADAPTIVE_PREPROCESSING = True  # NEW: Adaptive preprocessing
    SEGMENT_MODEL_PATH = os.path.join(MODEL_DIR, 'seatbelt_segmentation.pth')
    
    # Segmentation thresholds (CRITICAL ADJUSTMENTS)
    SEG_THRESHOLD = 0.3  # Lower threshold to detect more seatbelt pixels
    SEG_MIN_AREA = 100  # Minimum contour area
    SEG_DILATION_ITERATIONS = 3  # Dilate mask to expand seatbelt region
    SEG_EROSION_ITERATIONS = 1  # Light erosion to clean up
    
    # Device
    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # Create directories if they don't exist
    @staticmethod
    def create_directories():
        os.makedirs(Config.MODEL_DIR, exist_ok=True)
        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
        os.makedirs(Config.DATA_DIR, exist_ok=True)

# ============================================================================
# ENHANCED PREPROCESSING FUNCTIONS
# ============================================================================

def adaptive_histogram_equalization(image):
    """Apply CLAHE for better contrast"""
    lab = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return result

def detect_seatbelt_regions_advanced(image):
    """
    Advanced seatbelt detection using multiple methods:
    - Color space analysis (HSV, LAB)
    - Edge detection
    - Morphological operations
    """
    img_uint8 = (image * 255).astype(np.uint8)
    
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)
    
    # Seatbelts are typically dark colors (black, dark blue, dark gray)
    # Create mask for dark colors
    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, 255, 80])  # Low brightness
    mask_dark = cv2.inRange(hsv, lower_dark, upper_dark)
    
    # Also detect medium brightness areas (for lighter seatbelts)
    lower_medium = np.array([0, 0, 80])
    upper_medium = np.array([180, 100, 150])  # Low saturation + medium brightness
    mask_medium = cv2.inRange(hsv, lower_medium, upper_medium)
    
    # Combine masks
    mask_color = cv2.bitwise_or(mask_dark, mask_medium)
    
    # Edge detection
    edges = cv2.Canny(cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY), 50, 150)
    
    # Combine color and edge information
    combined_mask = cv2.bitwise_or(mask_color, edges)
    
    # Morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Dilate to expand regions
    combined_mask = cv2.dilate(combined_mask, kernel, iterations=Config.SEG_DILATION_ITERATIONS)
    
    return combined_mask.astype(np.float32) / 255.0

# ============================================================================
# U-NET SEGMENTATION MODEL (IMPROVED)
# ============================================================================

class DoubleConv(nn.Module):
    """Double convolution block with improved architecture"""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    """Improved U-Net model with residual connections"""
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()
        
        # Encoder (downsampling)
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(256, 512)
        
        # Decoder (upsampling)
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        
        # Final output
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)
    
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        x = self.pool1(enc1)
        
        enc2 = self.enc2(x)
        x = self.pool2(enc2)
        
        enc3 = self.enc3(x)
        x = self.pool3(enc3)
        
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder
        x = self.upconv3(x)
        x = torch.cat([x, enc3], dim=1)
        x = self.dec3(x)
        
        x = self.upconv2(x)
        x = torch.cat([x, enc2], dim=1)
        x = self.dec2(x)
        
        x = self.upconv1(x)
        x = torch.cat([x, enc1], dim=1)
        x = self.dec1(x)
        
        # Output with sigmoid
        x = self.final_conv(x)
        x = torch.sigmoid(x)
        
        return x

# ============================================================================
# CNN MODEL WITH POOLING TECHNIQUES
# ============================================================================

class SeatbeltCNN(nn.Module):
    """Custom CNN model for seatbelt detection"""
    
    def __init__(self, num_classes=2):
        super(SeatbeltCNN, self).__init__()
        
        # Block 1: Conv + Max Pooling
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 2: Conv + Average Pooling
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.avgpool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        # Block 3: Conv + Max Pooling
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 4: Conv + Average Pooling
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.avgpool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        # Global Average Pooling
        self.global_avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully Connected Layers
        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool1(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.avgpool1(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.maxpool2(x)
        
        # Block 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.avgpool2(x)
        
        # Global Average Pooling
        x = self.global_avgpool(x)
        x = x.view(x.size(0), -1)
        
        # Fully Connected Layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

# ============================================================================
# DATASET CLASS WITH ENHANCED SEGMENTATION
# ============================================================================

class SeatbeltDataset(Dataset):
    """Custom dataset for seatbelt detection with enhanced segmentation"""
    
    def __init__(self, image_paths, labels, image_size=416, 
                 segmentation_model=None, use_segmentation=False, 
                 use_adaptive_preprocessing=False):
        self.image_paths = image_paths
        self.labels = labels
        self.image_size = image_size
        self.segmentation_model = segmentation_model
        self.use_segmentation = use_segmentation
        self.use_adaptive_preprocessing = use_adaptive_preprocessing
        
    def __len__(self):
        return len(self.image_paths)
    
    def apply_adaptive_segmentation(self, image):
        """
        Apply advanced segmentation without neural network
        - Better for images with limited training data
        - Uses computer vision techniques
        """
        # Step 1: Preprocess
        if self.use_adaptive_preprocessing:
            image = adaptive_histogram_equalization(image)
        
        # Step 2: Detect seatbelt regions
        mask = detect_seatbelt_regions_advanced(image)
        
        # Step 3: Apply mask to image
        mask_3channel = cv2.cvtColor((mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR) / 255.0
        segmented_image = image * mask_3channel
        
        return segmented_image, mask
    
    def apply_neural_segmentation(self, image, device):
        """Apply U-Net neural network segmentation"""
        img_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            mask = self.segmentation_model(img_tensor)
        
        mask = mask.squeeze().cpu().numpy()
        
        # Post-processing
        mask = (mask * 255).astype(np.uint8)
        
        # Threshold adjustment (critical!)
        _, mask = cv2.threshold(mask, int(255 * Config.SEG_THRESHOLD), 255, cv2.THRESH_BINARY)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Dilate to expand regions
        mask = cv2.dilate(mask, kernel, iterations=Config.SEG_DILATION_ITERATIONS)
        
        # Apply mask
        mask_3channel = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) / 255.0
        segmented_image = image * mask_3channel
        
        return segmented_image
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        
        # Read and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Warning: Could not read {image_path}")
            return None
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))
        image = image.astype(np.float32) / 255.0
        
        # Apply segmentation based on method
        if self.use_segmentation:
            if Config.USE_ADAPTIVE_PREPROCESSING:
                # Use adaptive CV-based segmentation (RECOMMENDED for low data)
                image, _ = self.apply_adaptive_segmentation(image)
            elif self.segmentation_model is not None:
                # Use neural network segmentation
                image = self.apply_neural_segmentation(image, Config.DEVICE)
        
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return image, label

# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train_model(model, train_loader, val_loader, criterion, optimizer, 
                num_epochs, device, model_save_path):
    """Train the CNN classification model"""
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    print(f"Training Classification Model on device: {device}")
    print(f"Training will save to: {model_save_path}\n")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch [{batch_idx+1}/{len(train_loader)}], "
                      f"Loss: {loss.item():.4f}")
        
        avg_train_loss = running_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f"✅ Classification model saved at epoch {epoch+1}")
        
        print(f'Epoch [{epoch+1}/{num_epochs}], '
              f'Train Loss: {avg_train_loss:.4f}, '
              f'Val Loss: {avg_val_loss:.4f}\n')
    
    return train_losses, val_losses

# ============================================================================
# EVALUATION FUNCTION
# ============================================================================

def evaluate_model(model, test_loader, device):
    """Evaluate model on test set"""
    
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    print("\n" + "="*60)
    print("MODEL EVALUATION METRICS")
    print("="*60)
    print(f'Accuracy:  {accuracy:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall:    {recall:.4f}')
    print(f'F1-Score:  {f1:.4f}')
    print("="*60 + "\n")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'predictions': all_preds,
        'labels': all_labels
    }

# ============================================================================
# PLOT FUNCTION
# ============================================================================

def plot_training_history(train_losses, val_losses, save_path, title="Training History"):
    """Plot and save training history"""
    
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', marker='o', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', marker='s', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"✅ Plot saved to {save_path}")
    plt.close()

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main training pipeline with enhanced segmentation"""
    
    print("="*70)
    print("SEATBELT DETECTION - ENHANCED CNN WITH SMART SEGMENTATION")
    print("="*70 + "\n")
    
    # Create directories
    Config.create_directories()
    
    # Check GPU availability
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Using device: {Config.DEVICE}\n")
    
    # Print configuration
    print("⚙️  SEGMENTATION CONFIGURATION:")
    print(f"  - Use Segmentation: {Config.USE_SEGMENTATION}")
    print(f"  - Use Adaptive Preprocessing: {Config.USE_ADAPTIVE_PREPROCESSING}")
    print(f"  - Segmentation Threshold: {Config.SEG_THRESHOLD}")
    print(f"  - Dilation Iterations: {Config.SEG_DILATION_ITERATIONS}\n")
    
    # Load dataset
    print("📂 Loading dataset...\n")
    
    image_paths = []
    labels = []
    
    # Load images with seatbelt
    if os.path.exists(Config.WITH_SEATBELT_DIR):
        for img in os.listdir(Config.WITH_SEATBELT_DIR):
            if img.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_paths.append(os.path.join(Config.WITH_SEATBELT_DIR, img))
                labels.append(1)
        print(f"✅ Loaded {len([l for l in labels if l == 1])} images with seatbelt")
    else:
        print(f"⚠️  Directory not found: {Config.WITH_SEATBELT_DIR}")
    
    # Load images without seatbelt
    if os.path.exists(Config.WITHOUT_SEATBELT_DIR):
        for img in os.listdir(Config.WITHOUT_SEATBELT_DIR):
            if img.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_paths.append(os.path.join(Config.WITHOUT_SEATBELT_DIR, img))
                labels.append(0)
        print(f"✅ Loaded {len([l for l in labels if l == 0])} images without seatbelt")
    else:
        print(f"⚠️  Directory not found: {Config.WITHOUT_SEATBELT_DIR}")
    
    if len(image_paths) == 0:
        print("\n❌ ERROR: No images found!")
        return
    
    print(f"\n📊 Total images: {len(image_paths)}\n")
    
    # Split dataset
    print("🔀 Splitting dataset...\n")
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths, labels, test_size=0.3, random_state=42, stratify=labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )
    
    print(f"Training set: {len(train_paths)} images")
    print(f"Validation set: {len(val_paths)} images")
    print(f"Test set: {len(test_paths)} images\n")
    
    # Create datasets with adaptive preprocessing
    train_dataset = SeatbeltDataset(
        train_paths, train_labels, Config.IMAGE_SIZE,
        segmentation_model=None,
        use_segmentation=Config.USE_SEGMENTATION,
        use_adaptive_preprocessing=Config.USE_ADAPTIVE_PREPROCESSING
    )
    val_dataset = SeatbeltDataset(
        val_paths, val_labels, Config.IMAGE_SIZE,
        segmentation_model=None,
        use_segmentation=Config.USE_SEGMENTATION,
        use_adaptive_preprocessing=Config.USE_ADAPTIVE_PREPROCESSING
    )
    test_dataset = SeatbeltDataset(
        test_paths, test_labels, Config.IMAGE_SIZE,
        segmentation_model=None,
        use_segmentation=Config.USE_SEGMENTATION,
        use_adaptive_preprocessing=Config.USE_ADAPTIVE_PREPROCESSING
    )
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, 
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, 
                           shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, 
                            shuffle=False, num_workers=0)
    
    # Initialize model
    print("🏗️  Building model...\n")
    model = SeatbeltCNN(num_classes=2).to(Config.DEVICE)
    print(f"Model created successfully!\n")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=1e-5)
    
    # Train model
    print("🚀 Starting training...\n")
    model_save_path = os.path.join(Config.MODEL_DIR, 'seatbelt_cnn.pth')
    
    train_losses, val_losses = train_model(
        model, train_loader, val_loader, criterion, optimizer,
        Config.NUM_EPOCHS, Config.DEVICE, model_save_path
    )
    
    print("\n✅ Training completed!")
    
    # Plot training history
    plot_path = os.path.join(Config.OUTPUT_DIR, 'training_history.png')
    plot_training_history(train_losses, val_losses, plot_path)
    
    # Evaluate model
    print("\n📊 Evaluating model on test set...\n")
    metrics = evaluate_model(model, test_loader, Config.DEVICE)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"Model saved to: {model_save_path}")
    print(f"Training history: {plot_path}")
    print("="*70 + "\n")

if __name__ == '__main__':
    main()