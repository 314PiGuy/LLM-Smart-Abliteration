import torch
from tqdm import tqdm
from src.utils import find_layers

class ActivationCollector:
    def __init__(self, model, tokenizer, device="cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def get_activations(self, instructions, layers='all', batch_size=4, max_length=128):
        """
        Extracts the hidden states from specified layers for a list of instructions.
        """
        self.model.eval()
        
        try:
            layer_list = find_layers(self.model)
            num_layers = len(layer_list)
        except AttributeError:
             #if find layers fails fallback is to config
            if hasattr(self.model.config, "num_hidden_layers"):
                num_layers = self.model.config.num_hidden_layers
            elif hasattr(self.model.config, "n_layer"):
                num_layers = self.model.config.n_layer
            elif hasattr(self.model.config, "num_layers"):
                num_layers = self.model.config.num_layers
            else:
                raise AttributeError("Could not determine number of layers.")

        if layers == 'all':
            target_layers = list(range(num_layers))
        elif isinstance(layers, int):
            target_layers = [layers]
        else:
            target_layers = layers
            
        activations = {l: [] for l in target_layers}
        
        print(f"Collecting activations from layers {target_layers}...")
        
        with torch.no_grad():
            for i in tqdm(range(0, len(instructions), batch_size)):
                batch_texts = instructions[i:i+batch_size]
                
                #use chat tempalte if there doesnt really matter much tho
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
                    max_length=max_length
                ).to(self.device)
                
                outputs = self.model(**inputs, output_hidden_states=True)
                
                last_token_indices = inputs.attention_mask.sum(1) - 1
                
                for layer_idx in target_layers:
                    #hidden_states[0] is embeddings hidden_states[1] is layer 0 output.
                    #layer_idx corresponds to hidden_states[layer_idx + 1]
                    #i think models like gemma 3 have something weird going on structurally
                    
                    if layer_idx + 1 >= len(outputs.hidden_states):
                        idx_to_use = min(layer_idx + 1, len(outputs.hidden_states) - 1)
                    else:
                        idx_to_use = layer_idx + 1
                        
                    hidden_state = outputs.hidden_states[idx_to_use]
                    
                    for j, idx in enumerate(last_token_indices):
                        act = hidden_state[j, idx, :].cpu()
                        activations[layer_idx].append(act)
        
        for l in target_layers:
            activations[l] = torch.stack(activations[l])
            
        return activations
