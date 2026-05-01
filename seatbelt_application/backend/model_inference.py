import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
import os

# ============================================================================
# CNN MODEL DEFINITION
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
# MODEL INFERENCE CLASS
# ============================================================================

class SeatbeltDetector:
    """Seatbelt detection inference engine"""
    
    def __init__(self, model_path, device='cpu'):
        """
        Initialize the detector
        
        Args:
            model_path: Path to the trained model
            device: 'cpu' or 'cuda'
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = SeatbeltCNN(num_classes=2).to(self.device)
        
        # Load trained weights
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
            print(f"✅ Model loaded from {model_path}")
        else:
            print(f"⚠️  Model not found at {model_path}")
            raise FileNotFoundError(f"Model file not found at {model_path}")
        
        self.model.eval()
        
        # Class labels
        self.class_names = {0: 'No Seatbelt', 1: 'Seatbelt Detected'}
        self.class_colors = {0: (0, 0, 255), 1: (0, 255, 0)}
    
    def preprocess_image(self, image_path_or_array, image_size=416):
        """
        Preprocess image for inference
        
        Args:
            image_path_or_array: Path to image or numpy array
            image_size: Target image size
            
        Returns:
            Preprocessed tensor and original image
        """
        # Load image
        if isinstance(image_path_or_array, str):
            image = cv2.imread(image_path_or_array)
            if image is None:
                raise ValueError(f"Failed to load image from {image_path_or_array}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image_path_or_array.copy()
        
        # Store original for visualization
        original_image = image.copy()
        
        # Resize
        image = cv2.resize(image, (image_size, image_size))
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        
        # Convert to tensor (C, H, W)
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        
        return image_tensor.to(self.device), original_image
    
    def predict(self, image_path_or_array):
        """
        Predict seatbelt presence
        
        Args:
            image_path_or_array: Path to image or numpy array
            
        Returns:
            Dictionary with prediction results and original image
        """
        with torch.no_grad():
            # Preprocess
            image_tensor, original_image = self.preprocess_image(image_path_or_array)
            
            # Forward pass
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(outputs, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
            
            # Prepare result
            result = {
                'prediction': self.class_names[predicted_class],
                'class_id': predicted_class,
                'confidence': round(confidence * 100, 2),
                'no_seatbelt_prob': round(probabilities[0][0].item() * 100, 2),
                'seatbelt_prob': round(probabilities[0][1].item() * 100, 2),
            }
            
            return result, original_image
    
    def predict_batch(self, image_paths):
        """
        Predict on multiple images
        
        Args:
            image_paths: List of image paths
            
        Returns:
            List of prediction results
        """
        results = []
        for image_path in image_paths:
            try:
                result, _ = self.predict(image_path)
                results.append(result)
            except Exception as e:
                results.append({'error': str(e)})
        
        return results


# ============================================================================
# GLOBAL DETECTOR INSTANCE
# ============================================================================

detector = None

def initialize_detector(model_path, device='cpu'):
    """
    Initialize the global detector
    
    Args:
        model_path: Path to the trained model
        device: 'cpu' or 'cuda'
        
    Returns:
        SeatbeltDetector instance
    """
    global detector
    try:
        detector = SeatbeltDetector(model_path, device)
        print(f"✅ Detector initialized successfully!")
        return detector
    except Exception as e:
        print(f"❌ Error initializing detector: {e}")
        raise

def get_detector():
    """
    Get the global detector instance
    
    Returns:
        SeatbeltDetector instance or None
    """
    global detector
    return detector


# ============================================================================
# OPTIONAL: Test the module
# ============================================================================

if __name__ == '__main__':
    print("Testing model_inference module...\n")
    
    # Test model initialization
    model_path = 'models/seatbelt_cnn.pth'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    try:
        detector = initialize_detector(model_path, device)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error: {e}")