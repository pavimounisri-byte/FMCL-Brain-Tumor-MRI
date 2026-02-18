import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import FeatureMapContrast, TransformerClassifier
import yaml

# Load config
with open("configs/config.yaml") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

train_dataset = datasets.ImageFolder(config["train_dir"], transform=transform)
train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)

feature_model = FeatureMapContrast().to(device)
classifier = TransformerClassifier().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(list(feature_model.parameters()) +
                       list(classifier.parameters()),
                       lr=config["learning_rate"])

for epoch in range(config["epochs"]):
    feature_model.train()
    classifier.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        features = feature_model(images)
        outputs = classifier(features)

        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{config['epochs']}], Loss: {total_loss:.4f}")
