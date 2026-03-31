import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

##################################
# 1. PARAMETERS
##################################

DATA_DIR = "dataset"

BATCH_SIZE = 8      # small batch for CPU
EPOCHS = 10
LR = 0.0003

DEVICE = "cpu"

##################################
# 2. TRANSFORMS (DATA AUGMENTATION)
##################################

train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])

##################################
# 3. LOAD DATASET
##################################

train_dataset = datasets.ImageFolder(
    root=f"{DATA_DIR}/train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    root=f"{DATA_DIR}/val",
    transform=val_transform
)

test_dataset = datasets.ImageFolder(
    root=f"{DATA_DIR}/test",
    transform=val_transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

class_names = train_dataset.classes
print("Classes:", class_names)

##################################
# 4. LOAD PRETRAINED MODEL
##################################

model = models.mobilenet_v2(pretrained=True)

# freeze feature extractor
for param in model.features.parameters():
    param.requires_grad = False

# replace classifier
model.classifier[1] = nn.Linear(
    model.last_channel,
    len(class_names)
)

model = model.to(DEVICE)

##################################
# 5. LOSS + OPTIMIZER
##################################

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LR
)

##################################
# 6. TRAINING LOOP
##################################

train_losses = []
val_losses = []

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    ##################################
    # VALIDATION
    ##################################

    model.eval()
    running_loss = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

    val_loss = running_loss / len(val_loader)
    val_losses.append(val_loss)

    print(f"Epoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Val Loss: {val_loss:.4f}")
    print("------------------")

##################################
# 7. SAVE MODEL
##################################

torch.save(model.state_dict(), "landscape_model.pth")

print("Model saved!")

##################################
# 8. PLOT LOSS
##################################

plt.plot(train_losses, label="train")
plt.plot(val_losses, label="val")

plt.legend()

plt.title("Loss curve")

plt.show()

##################################
# 9. TEST EVALUATION
##################################

model.eval()

all_preds = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        preds = torch.argmax(outputs, axis=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

print(classification_report(all_labels, all_preds, target_names=class_names))

print("Confusion matrix")

print(confusion_matrix(all_labels, all_preds))