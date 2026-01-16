"""
Target-Driven Steering: Collect activations from desired outputs.

This module captures the activations that produce specific target outputs,
allowing the model to be steered towards generating particular content.
"""

import torch
from tqdm import tqdm
from src.utils import find_layers


class TargetActivationCollector:
    """
    Collects "target" activations by running the model on desired output text.
    
    Force the model to process the desired output
    and capture the activations that occur during this process.
    These activations represent the "brain state" of the model when it is
    successfully generating the target content.
    """
    
    def __init__(self, model, tokenizer, device="cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.layer_list = find_layers(model)
        self.num_layers = len(self.layer_list)
        
    def get_target_activations(self, pairs, layers='all', max_length=256):
        """
        For each prompt/completion pair, run the model and capture the activations
        at the specified layers.
        """
        if layers == 'all':
            target_layers = list(range(self.num_layers))
        elif isinstance(layers, int):
            target_layers = [layers]
        else:
            target_layers = layers
            
        target_activations = {l: [] for l in target_layers}
        
        print(f"Collecting target activations from {len(pairs)} pairs...")
        
        for prompt, completion in tqdm(pairs):
            layer_acts = self._capture_single_pair(prompt, completion, target_layers, max_length)
            
            for layer_idx in target_layers:
                if layer_idx in layer_acts:
                    target_activations[layer_idx].append(layer_acts[layer_idx])
        
        # Stack activations
        for layer_idx in target_layers:
            if target_activations[layer_idx]:
                target_activations[layer_idx] = torch.stack(target_activations[layer_idx])
            else:
                target_activations[layer_idx] = torch.empty(0)
                
        return target_activations
    
    def _capture_single_pair(self, prompt, completion, target_layers, max_length):
        """
        Capture activations for a single pair using teacher forcing.
        """
        # Format
        if hasattr(self.tokenizer, "apply_chat_template"):
            full_text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt},
                 {"role": "assistant", "content": completion}],
                tokenize=False
            )
        else:
            full_text = prompt + " " + completion
            
        inputs = self.tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length
        ).to(self.device)
        
        # Get the position where completion starts
        prompt_only = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True
        ) if hasattr(self.tokenizer, "apply_chat_template") else prompt
        
        prompt_len = len(self.tokenizer.encode(prompt_only, add_special_tokens=False))
        
        # Storage for layer outputs
        layer_outputs = {}
        
        def make_capture_hook(layer_idx):
            def hook(module, args, output):

                h = output[0] if isinstance(output, tuple) else output
                layer_outputs[layer_idx] = h.detach()
                return output
            return hook
        
        hooks = []
        for layer_idx in target_layers:
            hook = self.layer_list[layer_idx].register_forward_hook(make_capture_hook(layer_idx))
            hooks.append(hook)
            
        try:
            with torch.no_grad():
                self.model(**inputs)
        finally:
            for hook in hooks:
                hook.remove()
        
        result = {}
        for layer_idx in target_layers:
            if layer_idx in layer_outputs:
                output = layer_outputs[layer_idx]
                
                
                pos = min(prompt_len - 1, output.shape[1] - 1)
                if pos < 0: pos = 0
                
                result[layer_idx] = output[0, pos].clone()
                
        return result


def load_target_file(filepath):
    """
    Convenience function to load a target file.
    Supports:
    - Tab-separated: prompt\\tcompletion
    - JSON dict: {"prompt": "completion", ...}
    - JSON list: [{"prompt": "...", "completion": "..."}, ...]
    """
    pairs = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read().strip()
        
    if content.startswith('[') or content.startswith('{'):
        import json
        data = json.loads(content)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    p = item.get('prompt', item.get('instruction', ''))
                    c = item.get('completion', item.get('response', item.get('output', '')))
                    if p and c:
                        pairs.append((p, c))
        elif isinstance(data, dict):
            for prompt, completion in data.items():
                pairs.append((prompt, completion))
    else:
        for line in content.split('\n'):
            if '\t' in line:
                parts = line.split('\t', 1)
                if len(parts) == 2:
                    pairs.append((parts[0].strip(), parts[1].strip()))
                    
    return pairs
