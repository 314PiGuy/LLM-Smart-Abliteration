import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from src.train_classifier_refusal import ResidualClassifier

def train_classifier_target(target_acts, harmless_acts, layers, device="cuda", epochs=10, batch_size=32, lr=1e-3):
    """
    Trains a classifier for each specified layer to distinguish between target activations and harmless (baseline) residuals.
    target_acts: dict {layer_idx: tensor(N, dim)}
    harmless_acts: dict {layer_idx: tensor(N, dim)}
    """
    print("Training target classifiers...")
    classifiers = {}
    
    for layer_idx in layers:
        print(f"Training classifier for layer {layer_idx}...")
        
        t_acts = target_acts[layer_idx].to(device)
        hl_acts = harmless_acts[layer_idx].to(device)
        
        # Labels: 1 for Target, 0 for Harmless (Baseline)
        X = torch.cat([t_acts, hl_acts], dim=0)
        y = torch.cat([torch.ones(len(t_acts)), torch.zeros(len(hl_acts))], dim=0).to(device).unsqueeze(1).to(dtype=X.dtype)
        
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
