import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
from src.utils import get_hidden_dim, find_layers

class LinearTransformLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        # We want a matrix M such that y = Mx.
        # nn.Linear computes y = xA^T + b.
        # So if we want Mx, we need weight = M.
        # We initialize to Identity.
        self.linear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(hidden_dim))

    def forward(self, x):
        return self.linear(x)

class LinearTransformTrainer:
    def __init__(self, model, tokenizer, classifiers, device="cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.classifiers = classifiers
        self.device = device
        self.transforms = {} # (layer_idx, module_name) -> LinearTransformLayer
        
    def train(self, instructions, layers, epochs=5, batch_size=4, lr=1e-4, lambda_reg=0.1, lambda_orth=0.1, layers_per_step=1, target_class=1):
        print("Training linear steering matrices...")
        
        # Initialize transforms for Attn and MLP for each layer
        try:
            hidden_dim = get_hidden_dim(self.model.config)
        except AttributeError:
            hidden_dim = self.model.get_input_embeddings().weight.shape[1]
        
        # Freeze LLM
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
            
        # Hooks
        batch_losses = []
        
        def transform_hook(layer_idx, module_type):
            def hook(module, args):
                if not args:
                    return args
                    
                hidden_states = args[0]
                transform = self.transforms[(layer_idx, module_type)]
                # Apply linear transform
                # x' = M x
                return (transform(hidden_states),) + args[1:]
            return hook
            
        def loss_hook(layer_idx):
            def hook(module, args, output):
                # output is hidden_states (the residual stream after the layer)
                if isinstance(output, tuple):
                    hidden_states = output[0]
                else:
                    hidden_states = output
                
                # Calculate Compliance Loss
                classifier = self.classifiers[layer_idx]
                
                # Compliance: We want classifier(h) -> target_class
                # target_class=0: push toward harmless (original abliteration)
                # target_class=1: push toward target outputs (target-driven steering)
                logits = classifier(hidden_states)
                target_tensor = torch.full_like(logits, float(target_class))
                loss_cls = nn.BCEWithLogitsLoss()(logits, target_tensor)
                
                # Regularization: ||M - I||
                # We want M to be close to Identity
                loss_reg = 0
                
                # Orthogonal Regularization: Preserve information orthogonal to the refusal direction
                # We want the change (M-I)x to be mostly along the refusal direction.
                # So we minimize the component of (M-I)x that is orthogonal to the refusal vector.
                loss_orth = 0
                
                # Get refusal vector from classifier weights
                # classifier.linear.weight is (1, hidden_dim)
                w = classifier.linear.weight.data.squeeze()
                w_norm = w / (torch.norm(w) + 1e-8)
                
                for mod_type in ['attn', 'mlp']:
                    t = self.transforms[(layer_idx, mod_type)]
                    I = torch.eye(hidden_states.shape[-1], device=self.device, dtype=hidden_states.dtype)
                    
                    # 1. Magnitude Regularization
                    loss_reg += torch.norm(t.linear.weight - I, p='fro')
                    
                    # 2. Orthogonal Regularization
                    M_diff = t.linear.weight - I
                    
                    # Vectorized:
                    # dot products: w_norm @ M_diff -> (D,) vector of dot products for each column
                    dots = w_norm @ M_diff
                    # Projections: w_norm.unsqueeze(1) * dots.unsqueeze(0) -> (D, D)
                    projections = torch.outer(w_norm, dots)
                    orthogonals = M_diff - projections
                    loss_orth += torch.norm(orthogonals, p='fro')
                
                total_loss = loss_cls + lambda_reg * loss_reg + lambda_orth * loss_orth
                batch_losses.append(total_loss)
                
                # We don't modify output
                return output
            return hook

        layers_list = find_layers(self.model)
        dataset = DataLoader(instructions, batch_size=batch_size, shuffle=True)

        # Iterate over layers in chunks
        for i in range(0, len(layers), layers_per_step):
            current_layers = layers[i:i + layers_per_step]
            print(f"Training layers {current_layers}...")
            
            # Initialize transforms for these layers
            params = []
            for l in current_layers:
                self.transforms[(l, 'attn')] = LinearTransformLayer(hidden_dim).to(self.device).to(dtype=self.model.dtype)
                self.transforms[(l, 'mlp')] = LinearTransformLayer(hidden_dim).to(self.device).to(dtype=self.model.dtype)
                params.extend(list(self.transforms[(l, 'attn')].parameters()))
                params.extend(list(self.transforms[(l, 'mlp')].parameters()))
            
            optimizer = optim.Adam(params, lr=lr)
            
            # Register hooks for these layers
            handles = []
            for l in current_layers:
                layer = layers_list[l]
                handles.append(layer.self_attn.register_forward_pre_hook(transform_hook(l, 'attn')))
                handles.append(layer.mlp.register_forward_pre_hook(transform_hook(l, 'mlp')))
                handles.append(layer.register_forward_hook(loss_hook(l)))
            
            # Training Loop for this chunk
            for epoch in range(epochs):
                for batch_texts in tqdm(dataset, desc=f"Layers {current_layers} Epoch {epoch+1}"):
                    batch_losses.clear()
                    
                    # Tokenize
                    if hasattr(self.tokenizer, "apply_chat_template"):
                        formatted_batch = []
                        for text in batch_texts:
                            formatted = self.tokenizer.apply_chat_template(
                                [{"role": "user", "content": text}], 
                                tokenize=False, 
                                add_generation_prompt=True
                            )
                            formatted_batch.append(formatted)
                        batch_texts = formatted_batch
                    
                    inputs = self.tokenizer(
                        batch_texts, 
                        return_tensors="pt", 
                        padding=True, 
                        truncation=True, 
                        max_length=128
                    ).to(self.device)
                    
                    # Forward pass
                    self.model(**inputs)
                    
                    # Backward
                    if batch_losses:
                        # Average loss across all layers in this chunk
                        final_loss = torch.stack(batch_losses).mean()
                        
                        optimizer.zero_grad()
                        final_loss.backward()
                        optimizer.step()

            # Cleanup hooks for this chunk
            for h in handles:
                h.remove()
            
            # Clear cache
            torch.cuda.empty_cache()
            
    def save(self, path):
        os.makedirs(path, exist_ok=True)
        state = {k: v.state_dict() for k, v in self.transforms.items()}
        torch.save(state, os.path.join(path, "linear_transforms.pt"))
        print(f"Saved linear transforms to {path}")
