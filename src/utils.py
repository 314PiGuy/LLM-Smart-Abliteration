import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_model_and_tokenizer(model_path, device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bfloat16):
    """
    Loads the model and tokenizer from the specified path.
    """
    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True
    )
    return model, tokenizer

def save_model_and_tokenizer(model, tokenizer, output_path):
    """
    Saves the model and tokenizer to the specified path.
    """
    print(f"Saving model to {output_path}...")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    print("Model saved successfully.")

def get_hidden_dim(config):
    """
    Helper to get hidden dimension from config.
    """
    if hasattr(config, "hidden_size"):
        return config.hidden_size
    elif hasattr(config, "d_model"):
        return config.d_model
    elif hasattr(config, "n_embd"):
        return config.n_embd
    else:
        raise AttributeError("Could not determine hidden size from config.")

def find_layers(model):
    """
    Recursively find the ModuleList containing the layers.
    """
    if hasattr(model, "model"):
        if hasattr(model.model, "layers"):
            return model.model.layers
        if hasattr(model.model, "h"):
            return model.model.h
        if hasattr(model.model, "decoder"):
            return model.model.decoder.block
            
    if hasattr(model, "layers"):
        return model.layers
        
    # Recursive search
    def find_module_list(module, depth=0):
        if depth > 3: return None
        for name, child in module.named_children():
            if isinstance(child, nn.ModuleList):
                if len(child) > 4: # Heuristic
                    return child
            res = find_module_list(child, depth + 1)
            if res is not None:
                return res
        return None

    layers = find_module_list(model)
    if layers is None:
        raise AttributeError("Could not find layer list in model.")
    return layers
