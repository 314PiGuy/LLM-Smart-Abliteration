import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
from src.utils import get_hidden_dim

class ResidualClassifier(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        return self.linear(x)

def train_classifier_refusal(harmful_acts, harmless_acts, layers, device="cuda", epochs=10, batch_size=32, lr=1e-3):
    """
    Trains a classifier for each specified layer to distinguish between harmful (refusal) and harmless (compliance) residuals.
    harmful_acts: dict {layer_idx: tensor(N, dim)}
    harmless_acts: dict {layer_idx: tensor(N, dim)}
    """
    print("Training refusal classifiers...")
    classifiers = {}
    
    for layer_idx in layers:
        print(f"Training classifier for layer {layer_idx}...")
        
        h_acts = harmful_acts[layer_idx].to(device)
        hl_acts = harmless_acts[layer_idx].to(device)
        
        # Labels: 1 for Harmful (Refusal), 0 for Harmless (Compliance)
        X = torch.cat([h_acts, hl_acts], dim=0)
        y = torch.cat([torch.ones(len(h_acts)), torch.zeros(len(hl_acts))], dim=0).to(device).unsqueeze(1).to(dtype=X.dtype)
        
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        classifier = ResidualClassifier(X.shape[1]).to(device).to(dtype=X.dtype)
        optimizer = optim.Adam(classifier.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()
        
        classifier.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = classifier(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
                preds = (torch.sigmoid(outputs) > 0.5).float()
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)
        
        acc = correct / total
        print(f"Classifier {layer_idx} trained. Final Accuracy: {acc:.4f}")
        classifiers[layer_idx] = classifier
        
    return classifiers

def save_classifiers(classifiers, path):
    os.makedirs(path, exist_ok=True)
    state = {k: v.state_dict() for k, v in classifiers.items()}
    torch.save(state, os.path.join(path, "classifiers.pt"))
    print(f"Saved classifiers to {path}")

def load_classifiers(path, layers, model, device="cuda"):
    # Load pre-trained classifiers
    c_path = os.path.join(path, "classifiers.pt")
    classifiers = {}
    
    if os.path.exists(c_path):
        print(f"Loading classifiers from {c_path}...")
        classifiers_state = torch.load(c_path)
        try:
            hidden_dim = get_hidden_dim(model.config)
        except AttributeError:
            hidden_dim = model.get_input_embeddings().weight.shape[1]
            
        for l in layers:
            if l in classifiers_state:
                classifiers[l] = ResidualClassifier(hidden_dim).to(device).to(dtype=model.dtype)
                classifiers[l].load_state_dict(classifiers_state[l])
                classifiers[l].eval() # Freeze classifiers
    else:
        print(f"Classifiers not found at {c_path}.")
        
    return classifiers
