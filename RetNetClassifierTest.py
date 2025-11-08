import os
import csv
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_curve, auc, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from torchvision import transforms, models
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn

# === Device setup ===
device = "cuda" if torch.cuda.is_available() else "cpu"

# === Paths ===
test_folder = "synthetic_test"
base_dir = "/Users/saharakaul/Desktop/2024:2025/ARTORGInternship/EyeClassification/Kaggle/diabetic-retinopathy-detection/SyntheticDataset"
test_dir = os.path.join(base_dir, test_folder)
model_path = "/Users/saharakaul/Desktop/2024:2025/ARTORGInternship/EyeClassification/RetNetClassifier/model_results_diverse_trainingset/retnet_diverse_trainingset_model.pth"
output_dir = os.path.join(base_dir, "test_newmodel_old_test")
os.makedirs(output_dir, exist_ok=True)

# Directory for misclassified images
misclassified_dir = os.path.join(output_dir, "misclassified")
os.makedirs(misclassified_dir, exist_ok=True)

# Directory for false positives with text present
text_fp_dir = os.path.join(misclassified_dir, "text_false_positives")
os.makedirs(text_fp_dir, exist_ok=True)
text_fp_count = 0
text_fp_list = []

# === Dataset loader ===
def load_dataset_from_csv(folder):
    dataset_dir = os.path.join(base_dir, folder)
    labels_csv = os.path.join(dataset_dir, "labels.csv")

    image_paths, labels, text_flags = [], [], []
    with open(labels_csv, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            image_paths.append(os.path.join(dataset_dir, row["filename"]))
            labels.append(int(row["label"]))
            text_flags.append(int(row.get("text_present", 0)))
    return image_paths, labels, text_flags

# === Custom Dataset ===
class PiiDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label, self.image_paths[idx]

# === Transform ===
transform = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# === Load test data ===
test_image_paths, test_labels, test_text_flags = load_dataset_from_csv(test_folder)
test_dataset = PiiDataset(test_image_paths, test_labels, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# === Load model ===
model = models.resnet18(pretrained=False)
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 64),
    nn.ReLU(),
    nn.Linear(64, 2)
)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# === Testing ===
all_labels = []
all_probs = []
all_preds = []

example_cases = {
    'high_correct': None,
    'high_wrong': None,
    'low_correct': None,
    'low_wrong': None
}

with torch.no_grad():
    idx = 0
    for data, labels, paths in test_loader:
        data, labels = data.to(device), labels.to(device)
        output = model(data)
        probs = torch.softmax(output, dim=1)
        preds = output.argmax(dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

        confidences = torch.max(probs, dim=1)[0]
        for i in range(len(labels)):
            correct = preds[i] == labels[i]
            confidence = confidences[i].item()
            path = paths[i]
            true_label = labels[i].item()
            pred_label = preds[i].item()
            text_present = test_text_flags[idx]

            # Save misclassified images
            if not correct:
                misclassified_img = Image.open(path).convert("RGB")
                filename = os.path.basename(path)
                save_path = os.path.join(misclassified_dir, f"true{true_label}_pred{pred_label}_{filename}")
                misclassified_img.save(save_path)

                # Save false positives with text
                if true_label == 0 and pred_label == 1 and text_present == 1:
                    text_fp_count += 1
                    text_fp_filename = os.path.basename(path)
                    text_fp_path = os.path.join(text_fp_dir, f"textfp_{text_fp_filename}")
                    misclassified_img.save(text_fp_path)
                    text_fp_list.append({
                        "filename": text_fp_filename,
                        "true_label": true_label,
                        "predicted_label": pred_label,
                        "confidence": confidence,
                        "text_present": text_present
                    })

            # Save example cases
            if correct and confidence > 0.9 and example_cases['high_correct'] is None:
                example_cases['high_correct'] = (path, true_label, pred_label, confidence)
            elif not correct and confidence > 0.9 and example_cases['high_wrong'] is None:
                example_cases['high_wrong'] = (path, true_label, pred_label, confidence)
            elif correct and confidence < 0.6 and example_cases['low_correct'] is None:
                example_cases['low_correct'] = (path, true_label, pred_label, confidence)
            elif not correct and confidence < 0.6 and example_cases['low_wrong'] is None:
                example_cases['low_wrong'] = (path, true_label, pred_label, confidence)

            idx += 1

# === Metrics ===
accuracy = accuracy_score(all_labels, all_preds)
fpr, tpr, _ = roc_curve(all_labels, all_probs)
roc_auc = auc(fpr, tpr)

print(f"✅ Test Accuracy: {accuracy:.4f}")
print(f"✅ Test ROC AUC: {roc_auc:.4f}")

# === Save ROC Curve ===
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"Test ROC (AUC = {roc_auc:.2f})", color="darkorange")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Test ROC Curve")
plt.legend(loc="lower right")
roc_path = os.path.join(output_dir, "test_roc_curve.png")
plt.savefig(roc_path)
plt.close()
print(f"✅ ROC curve saved to {roc_path}")

# === Confusion Matrix ===
cm = confusion_matrix(all_labels, all_preds)
tn, fp, fn, tp = cm.ravel()
false_positives = fp
false_negatives = fn

print("\n=== Confusion Matrix ===")
print(cm)
print(f"❌ Incorrectly predicted as 1 (False Positives): {false_positives}")
print(f"❌ Incorrectly predicted as 0 (False Negatives): {false_negatives}")

# === Save Confusion Matrix ===
plt.figure(figsize=(6, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
disp.plot(cmap=plt.cm.Blues, values_format='d')
plt.title("Confusion Matrix")
cm_path = os.path.join(output_dir, "confusion_matrix.png")
plt.savefig(cm_path, bbox_inches='tight')
plt.close()
print(f"✅ Confusion matrix saved to {cm_path}")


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

# === Save text false positive summary ===
text_fp_csv_path = os.path.join(text_fp_dir, "text_false_positives_summary.csv")
pd.DataFrame(text_fp_list).to_csv(text_fp_csv_path, index=False)
print(f"\n📁 Saved {text_fp_count} false positives with text to: {text_fp_dir}")
print(f"📄 Summary CSV: {text_fp_csv_path}")

# === Summary ===
print("\n=== Test Summary ===")
print(f"Test Accuracy: {accuracy:.4f}")
print(f"Test AUC: {roc_auc:.4f}")
print(f"ROC curve: {roc_path}")
print(f"Confusion matrix: {cm_path}")
print(f"False Positives (predicted 1 but true 0): {false_positives}")
print(f"False Negatives (predicted 0 but true 1): {false_negatives}")
print(f"False Positives with Text Present: {text_fp_count}")
print(f"Text FP images and summary saved in: {text_fp_dir}")
print("Example cases:")
for case_name, path in saved_examples.items():
    print(f"- {case_name}: {path}")
print(f"Misclassified images saved to: {misclassified_dir}")
print(f"\n✅ All test results saved to {output_dir}")
