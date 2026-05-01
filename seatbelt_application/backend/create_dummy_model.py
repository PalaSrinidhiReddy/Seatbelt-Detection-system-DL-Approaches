import torch
import torch.nn as nn
import os
import sys

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("Creating dummy model for testing...\n")

# Create models folder if it doesn't exist
os.makedirs('models', exist_ok=True)

# Import the model class from model_inference
try:
    from model_inference import SeatbeltCNN
    print("✅ Imported SeatbeltCNN from model_inference")
except ImportError as e:
    print(f"❌ Error importing SeatbeltCNN: {e}")
    print("Creating model class directly...")
    
    # Define model class inline if import fails
    class SeatbeltCNN(nn.Module):
        def __init__(self, num_classes=2):
            super(SeatbeltCNN, self).__init__()
            
            self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(32)
            self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
            
            self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(64)
            self.avgpool1 = nn.AvgPool2d(kernel_size=2, stride=2)
            
            self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(128)
            self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
            
            self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
            self.bn4 = nn.BatchNorm2d(256)
            self.avgpool2 = nn.AvgPool2d(kernel_size=2, stride=2)
            
            self.global_avgpool = nn.AdaptiveAvgPool2d((1, 1))
            
            self.fc1 = nn.Linear(256, 128)
            self.dropout = nn.Dropout(0.5)
            self.fc2 = nn.Linear(128, num_classes)
        
        def forward(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = torch.nn.functional.relu(x)
            x = self.maxpool1(x)
            
            x = self.conv2(x)
            x = self.bn2(x)
            x = torch.nn.functional.relu(x)
            x = self.avgpool1(x)
            
            x = self.conv3(x)
            x = self.bn3(x)
            x = torch.nn.functional.relu(x)
            x = self.maxpool2(x)
            
            x = self.conv4(x)
            x = self.bn4(x)
            x = torch.nn.functional.relu(x)
            x = self.avgpool2(x)
            
            x = self.global_avgpool(x)
            x = x.view(x.size(0), -1)
            
            x = self.fc1(x)
            x = torch.nn.functional.relu(x)
            x = self.dropout(x)
            x = self.fc2(x)
            
            return x

# Create model instance
print("Creating SeatbeltCNN model...")
model = SeatbeltCNN(num_classes=2)

# Save the model weights
model_path = 'models/seatbelt_cnn.pth'
print(f"Saving model to {model_path}...")
torch.save(model.state_dict(), model_path)

# Get file size
file_size_mb = os.path.getsize(model_path) / (1024 * 1024)

print("\n" + "="*60)
print("✅ SUCCESS!")
print("="*60)
print(f"✅ Dummy model created and saved")
print(f"📁 Location: {os.path.abspath(model_path)}")
print(f"📊 File size: {file_size_mb:.2f} MB")
print("="*60 + "\n")

print("The model is ready for testing!")
print("Note: This is a DUMMY model with random weights.")
print("It will make predictions but they won't be accurate.\n")

print("Next steps:")
print("1. Start backend: python app.py")
print("2. Backend will load this model")
print("3. Frontend webcam/upload will make predictions")
print("4. Later, replace with your actual trained model\n")