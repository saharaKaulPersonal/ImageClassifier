import os
import csv
import random
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc

# === Output Directory Setup ===
output_dir = "model_results_diverse_trainingset" #Where results are saved
os.makedirs(output_dir, exist_ok=True) #Make folder 

# === Device setup ===
device = "cuda" if torch.cuda.is_available() else "cpu" 
torch.manual_seed(1234) 
if device == 'cuda':
    torch.cuda.manual_seed_all(1234)

# === Dataset loader ===
def load_dataset_from_csv(folder):
    dataset_dir = os.path.join("Desktop/2024:2025/ARTORGInternship/EyeClassification/Kaggle/diabetic-retinopathy-detection/SyntheticDataset", folder) #Get path for image pathway
    labels_csv = os.path.join(dataset_dir, "labels.csv") #Labels path

    image_paths, labels = [], []
    #Loop through all labels and get the label
    with open(labels_csv, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            image_paths.append(os.path.join(dataset_dir, row["filename"]))
            labels.append(int(row["label"]))
    return image_paths, labels

# === Custom Dataset ===
class PiiDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        #Opens image and returns it
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label, self.image_paths[idx]

# === Data Transformations ===
transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomRotation(5),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# === Load and split dataset ===
image_paths, labels = load_dataset_from_csv("synthetic_train_balanced_variants") 
combined = list(zip(image_paths, labels))
random.seed(1234)
random.shuffle(combined)
image_paths[:], labels[:] = zip(*combined)

split_idx = int(0.8 * len(image_paths))
train_paths, val_paths = image_paths[:split_idx], image_paths[split_idx:]
train_labels, val_labels = labels[:split_idx], labels[split_idx:]

train_dataset = PiiDataset(train_paths, train_labels, transform=transform)
val_dataset = PiiDataset(val_paths, val_labels, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# === ResNet18 Model Setup ===
model = models.resnet18(pretrained=True)
for name, param in model.named_parameters():
    if "layer4" in name or "fc" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.2), #Should it be lower? --> could cause underfitting? 
    nn.Linear(256, 64),
    nn.ReLU(),
    nn.Linear(64, 2)
)
model = model.to(device)

# === Loss and Optimizer ===
class_counts = [train_labels.count(0), train_labels.count(1)]
weights = [1.0 / c for c in class_counts]
criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights).to(device))
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-4)

# === Training Loop ===
epochs = 15
train_losses, val_losses = [], []
best_val_loss = float('inf')
best_model_path = os.path.join(output_dir, "retnet_diverse_trainingset_model.pth")

# ROC tracking
train_all_labels, train_all_probs = [], []
val_all_labels, val_all_probs = [], []

# For example images
example_cases = {
    'high_correct': None,
    'high_wrong': None,
    'low_correct': None,
    'low_wrong': None
}

for epoch in range(epochs):
    # === Training ===
    model.train()
    running_train_loss, train_acc = 0.0, 0.0
    for data, label, _ in train_loader:
        data, label = data.to(device), label.to(device)
        output = model(data)
        loss = criterion(output, label)

        probs = torch.softmax(output, dim=1)
        train_all_probs.extend(probs[:, 1].detach().cpu().numpy())
        train_all_labels.extend(label.detach().cpu().numpy())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        acc = (output.argmax(dim=1) == label).float().mean()
        train_acc += acc.item() / len(train_loader)
        running_train_loss += loss.item() / len(train_loader)

    # === Validation ===
    model.eval()
    val_loss, val_acc = 0.0, 0.0
    with torch.no_grad():
        for data, label, paths in val_loader:
            data, label = data.to(device), label.to(device)
            output = model(data)
            loss = criterion(output, label)

            acc = (output.argmax(dim=1) == label).float().mean()
            val_acc += acc.item() / len(val_loader)
            val_loss += loss.item() / len(val_loader)

            probs = torch.softmax(output, dim=1)
            val_all_probs.extend(probs[:, 1].cpu().numpy())
            val_all_labels.extend(label.cpu().numpy())

            preds = output.argmax(dim=1)
            confidences = torch.max(probs, dim=1)[0]
            for i in range(len(label)):
                correct = preds[i] == label[i]
                confidence = confidences[i].item()
                path = paths[i]
                if correct and confidence > 0.9 and example_cases['high_correct'] is None:
                    example_cases['high_correct'] = (path, label[i].item(), preds[i].item(), confidence)
                elif not correct and confidence > 0.9 and example_cases['high_wrong'] is None:
                    example_cases['high_wrong'] = (path, label[i].item(), preds[i].item(), confidence)
                elif correct and confidence < 0.6 and example_cases['low_correct'] is None:
                    example_cases['low_correct'] = (path, label[i].item(), preds[i].item(), confidence)
                elif not correct and confidence < 0.6 and example_cases['low_wrong'] is None:
                    example_cases['low_wrong'] = (path, label[i].item(), preds[i].item(), confidence)

    print(f"Epoch {epoch+1}: Train Acc: {train_acc:.4f}, Train Loss: {running_train_loss:.4f} | Val Acc: {val_acc:.4f}, Val Loss: {val_loss:.4f}")
    
    train_losses.append(running_train_loss)
    val_losses.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)
        print(f"✅ Best model updated at epoch {epoch+1}")

# === Combined ROC Curve ===
train_fpr, train_tpr, _ = roc_curve(train_all_labels, train_all_probs)
train_auc = auc(train_fpr, train_tpr)

val_fpr, val_tpr, _ = roc_curve(val_all_labels, val_all_probs)
val_auc = auc(val_fpr, val_tpr)

plt.figure(figsize=(8, 6))
plt.plot(train_fpr, train_tpr, label=f"Train ROC (AUC = {train_auc:.2f})", color="blue")
plt.plot(val_fpr, val_tpr, label=f"Val ROC (AUC = {val_auc:.2f})", color="darkorange")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Training vs Validation ROC Curve")
plt.legend(loc="lower right")
combined_roc_path = os.path.join(output_dir, "combined_roc_curve.png")
plt.savefig(combined_roc_path)
plt.close()
print(f"✅ Combined ROC curve saved to {combined_roc_path}")

# === Training/Validation Loss Plot ===
plt.figure(figsize=(10, 5))
plt.plot(range(1, epochs + 1), train_losses, label='Train Loss')
plt.plot(range(1, epochs + 1), val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.grid(True)
loss_plot_path = os.path.join(output_dir, "training_plot.png")
plt.savefig(loss_plot_path)
plt.close()
print(f"✅ Training plot saved to {loss_plot_path}")

# === Save Example Cases ===
def save_example_case(title, case, output_dir):
    if case is None:
        print(f"No example found for {title}")
        return None
    path, true_label, pred_label, confidence = case
    img = Image.open(path).convert("RGB")
    plt.figure()
    plt.imshow(img)
    plt.title(f"{title}\nTrue: {true_label}, Pred: {pred_label}\nConfidence: {confidence:.2f}")
    plt.axis('off')
    filename = f"{title.lower().replace(' ', '_')}.png"
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    return save_path

examples_dir = os.path.join(output_dir, "example_cases")
os.makedirs(examples_dir, exist_ok=True)

saved_examples = {}
for case_name, case_data in example_cases.items():
    title = case_name.replace('_', ' ').title()
    save_path = save_example_case(title, case_data, examples_dir)
    if save_path:
        saved_examples[case_name] = save_path
        print(f"✅ Example case saved to {save_path}")

# === Summary ===
print("\n=== Summary of Saved Files ===")
print(f"Model weights: {best_model_path}")
print(f"Combined ROC curve: {combined_roc_path}")
print(f"Training plot: {loss_plot_path}")
print("Example cases:")
for case_name, path in saved_examples.items():
    print(f"- {case_name}: {path}")
print(f"\n✅ All results saved to directory: {output_dir}")
