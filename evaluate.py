import torch
from sklearn.metrics import classification_report
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import FeatureMapContrast, TransformerClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

test_dataset = datasets.ImageFolder("data/test", transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

feature_model = FeatureMapContrast().to(device)
classifier = TransformerClassifier().to(device)

feature_model.eval()
classifier.eval()

all_preds, all_labels = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        features = feature_model(images)
        outputs = classifier(features)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

print(classification_report(all_labels, all_preds))
