import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
import os
import numpy as np
from tqdm import tqdm

# Import model
from model_inference import SeatbeltCNN

print("="*60)
print("SEATBELT DETECTION MODEL TRAINING")
print("="*60 + "\n")

# Check if CUDA is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

# ============================================================
# STEP 1: PREPARE YOUR DATA
# ============================================================

print("⚠️  IMPORTANT: You need training data!")
print("\nTo train a model, you need:")
print("  1. A folder with images: training_data/")
print("  2. Subfolder: training_data/seatbelt/ (images WITH seatbelts)")
print("  3. Subfolder: training_data/no_seatbelt/ (images WITHOUT seatbelts)")
print("\nExample structure:")
print("  training_data/")
print("  ├── seatbelt/")
print("  │   ├── image1.jpg")
print("  │   ├── image2.jpg")
print("  │   └── ... (many images)")
print("  └── no_seatbelt/")
print("      ├── image1.jpg")
print("      ├── image2.jpg")
print("      └── ... (many images)")
print("\n" + "="*60 + "\n")

# Check if training data exists
data_dir = 'training_data'
if not os.path.exists(data_dir):
    print("❌ ERROR: training_data folder not found!")
    print(f"Creating dummy training data folder structure...")
    os.makedirs(f'{data_dir}/seatbelt', exist_ok=True)
    os.makedirs(f'{data_dir}/no_seatbelt', exist_ok=True)
    print(f"✅ Created: {os.path.abspath(data_dir)}")
    print("\nNow add your images:")
    print(f"  1. Add images WITH seatbelts to: {data_dir}/seatbelt/")
    print(f"  2. Add images WITHOUT seatbelts to: {data_dir}/no_seatbelt/")
    print("\nThen run this script again!")
    exit()

# ============================================================
# STEP 2: LOAD TRAINING DATA
# ============================================================

class SeatbeltDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Load seatbelt images (label: 1)
        seatbelt_dir = os.path.join(root_dir, 'seatbelt')
        if os.path.exists(seatbelt_dir):
            for img in os.listdir(seatbelt_dir):
                if img.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.images.append(os.path.join(seatbelt_dir, img))
                    self.labels.append(1)
        
        # Load no_seatbelt images (label: 0)
        no_seatbelt_dir = os.path.join(root_dir, 'no_seatbelt')
        if os.path.exists(no_seatbelt_dir):
            for img in os.listdir(no_seatbelt_dir):
                if img.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.images.append(os.path.join(no_seatbelt_dir, img))
                    self.labels.append(0)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        try:
            img = Image.open(self.images[idx]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img, self.labels[idx]
        except:
            # Return dummy image if loading fails
            dummy = torch.zeros(3, 416, 416)
            return dummy, self.labels[idx]

# Data transforms
transform = transforms.Compose([
    transforms.Resize((416, 416)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Load dataset
print("Loading training data...")
dataset = SeatbeltDataset(data_dir, transform=transform)

if len(dataset) == 0:
    print("❌ ERROR: No images found in training_data!")
    print("Please add images to:")
    print(f"  {os.path.abspath(data_dir)}/seatbelt/")
    print(f"  {os.path.abspath(data_dir)}/no_seatbelt/")
    exit()

print(f"✅ Found {len(dataset)} images\n")

# Split data: 80% train, 20% test
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(
    dataset, [train_size, test_size]
)

# Data loaders
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"Training samples: {len(train_dataset)}")
print(f"Testing samples: {len(test_dataset)}")
print(f"Batch size: {batch_size}\n")

# ============================================================
# STEP 3: CREATE MODEL
# ============================================================

print("Creating model...")
model = SeatbeltCNN(num_classes=2).to(device)
print("✅ Model created\n")

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ============================================================
# STEP 4: TRAINING LOOP
# ============================================================

num_epochs = 10
print(f"Starting training for {num_epochs} epochs...\n")

best_accuracy = 0

for epoch in range(num_epochs):
    # Training
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
    
    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Statistics
        train_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    train_accuracy = 100 * correct / total
    train_loss = train_loss / len(train_loader)
    
    # Testing
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    test_accuracy = 100 * correct / total
    test_loss = test_loss / len(test_loader)
    
    print(f"\n  Train - Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2f}%")
    print(f"  Test  - Loss: {test_loss:.4f}, Accuracy: {test_accuracy:.2f}%")
    
    # Save best model
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        print(f"  ✅ Saving best model (Accuracy: {test_accuracy:.2f}%)")
        
        os.makedirs('models', exist_ok=True)
        torch.save(model.state_dict(), 'models/seatbelt_cnn.pth')

print("\n" + "="*60)
print("��� TRAINING COMPLETE!")
print("="*60)
print(f"Best test accuracy: {best_accuracy:.2f}%")
print(f"Model saved to: models/seatbelt_cnn.pth")
print("\nNext steps:")
print("1. Restart backend: python app.py")
print("2. Test with your frontend")
print("3. Should now make accurate predictions! ✅")