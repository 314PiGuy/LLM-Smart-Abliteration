import argparse
import torch
import os
import shutil
from huggingface_hub import hf_hub_download
from src.utils import load_model_and_tokenizer, find_layers

def main():
    parser = argparse.ArgumentParser(description="Merge Linear Steering Matrices into Model Weights")
    parser.add_argument("--model_path", type=str, required=True, help="Base model path")
    parser.add_argument("--load_path", type=str, default="steering_components", help="Path to trained linear transforms")
    parser.add_argument("--output_path", type=str, default="merged_model", help="Output directory for merged model")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    print(f"Loading base model from {args.model_path}...")
    model, tokenizer = load_model_and_tokenizer(args.model_path, device=args.device)
    
    t_path = os.path.join(args.load_path, "linear_transforms.pt")
    if not os.path.exists(t_path):
        print(f"Linear transforms not found at {t_path}")
        return
        
    print(f"Loading transforms from {t_path}...")
    transforms_state = torch.load(t_path)
    
    # Interactive Testing Loop
    print("\n--- Interactive Testing Mode ---")
    print("You can test different coefficients before saving.")
    print("The coefficient scales the steering matrix M: M_effective = I + coeff * (M - I)")
    
    # Pre-load M matrices
    # Keep them on CPU to save VRAM
    Ms = {}
    for key, state_dict in transforms_state.items():
        Ms[key] = state_dict['linear.weight'].cpu()

    # Store original weights for relevant layers
    # Keep them on CPU to save VRAM
    print("Backing up original weights...")
    original_weights = {}
    layers_list = find_layers(model)
    with torch.no_grad():
        for key in Ms.keys():
            layer_idx, module_type = key
            layer = layers_list[layer_idx]
            if module_type == 'attn':
                original_weights[(layer_idx, 'attn', 'q')] = layer.self_attn.q_proj.weight.data.clone().cpu()
                original_weights[(layer_idx, 'attn', 'k')] = layer.self_attn.k_proj.weight.data.clone().cpu()
                original_weights[(layer_idx, 'attn', 'v')] = layer.self_attn.v_proj.weight.data.clone().cpu()
            elif module_type == 'mlp':
                original_weights[(layer_idx, 'mlp', 'gate')] = layer.mlp.gate_proj.weight.data.clone().cpu()
                original_weights[(layer_idx, 'mlp', 'up')] = layer.mlp.up_proj.weight.data.clone().cpu()

    def apply_steering(coefficient):
        print(f"Applying steering with coefficient {coefficient}...")
        layers_list = find_layers(model)
        with torch.no_grad():
            for key, M_cpu in Ms.items():
                layer_idx, module_type = key
                layer = layers_list[layer_idx]
                
                # Move M to device for computation
                M = M_cpu.to(args.device)
                
                #interpolate between Identity (no steering) and M (full steering).
                # effective M is I + coeff * (M - I)
                I = torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
                M_eff = I + coefficient * (M - I)
                
                if module_type == 'attn':
                    # Reset to original first (move from CPU to device)
                    layer.self_attn.q_proj.weight.data = original_weights[(layer_idx, 'attn', 'q')].to(args.device)
                    layer.self_attn.k_proj.weight.data = original_weights[(layer_idx, 'attn', 'k')].to(args.device)
                    layer.self_attn.v_proj.weight.data = original_weights[(layer_idx, 'attn', 'v')].to(args.device)
                    
                    # Apply
                    layer.self_attn.q_proj.weight.data = torch.matmul(layer.self_attn.q_proj.weight.data, M_eff)
                    layer.self_attn.k_proj.weight.data = torch.matmul(layer.self_attn.k_proj.weight.data, M_eff)
                    layer.self_attn.v_proj.weight.data = torch.matmul(layer.self_attn.v_proj.weight.data, M_eff)
                    
                elif module_type == 'mlp':
                    # Reset
                    layer.mlp.gate_proj.weight.data = original_weights[(layer_idx, 'mlp', 'gate')].to(args.device)
                    layer.mlp.up_proj.weight.data = original_weights[(layer_idx, 'mlp', 'up')].to(args.device)
                    
                    # Apply
                    layer.mlp.gate_proj.weight.data = torch.matmul(layer.mlp.gate_proj.weight.data, M_eff)
                    layer.mlp.up_proj.weight.data = torch.matmul(layer.mlp.up_proj.weight.data, M_eff)
                
                # Clean up M to free VRAM
                del M
                del M_eff
                del I
        
        torch.cuda.empty_cache()

    # Initial application (coeff=1.0)
    current_coeff = 1.0
    apply_steering(current_coeff)
    
    while True:
        print(f"\nCurrent Coefficient: {current_coeff}")
        print("Commands: 'chat', 'coeff <val>', 'save', 'quit'")
        cmd = input(">> ").strip().lower()
        
        if cmd == 'quit':
            return
            
        elif cmd == 'save':
            print(f"Saving merged model with coefficient {current_coeff} to {args.output_path}...")
            model.save_pretrained(args.output_path)
            tokenizer.save_pretrained(args.output_path)
            
            # Retrieve tokenizer.model for GGUF conversion
            print("Retrieving tokenizer.model...")
            try:
                if os.path.isdir(args.model_path):
                    src = os.path.join(args.model_path, "tokenizer.model")
                    if os.path.exists(src):
                        shutil.copy2(src, os.path.join(args.output_path, "tokenizer.model"))
                        print("Copied tokenizer.model from local source.")
                    else:
                        print("Warning: tokenizer.model not found in local source.")
                else:
                    # Try to download from Hub
                    try:
                        hf_hub_download(repo_id=args.model_path, filename="tokenizer.model", local_dir=args.output_path, local_dir_use_symlinks=False)
                        print("Downloaded tokenizer.model from Hub.")
                    except Exception as e:
                        print(f"Warning: Could not download tokenizer.model from Hub: {e}")
            except Exception as e:
                print(f"Warning: Error handling tokenizer.model: {e}")
                
            print("Done!")
            return
            
        elif cmd.startswith('coeff '):
            try:
                val = float(cmd.split()[1])
                current_coeff = val
                apply_steering(current_coeff)
            except ValueError:
                print("Invalid number.")
                
        elif cmd == 'chat':
            print("Enter prompt (or 'back' to stop chatting):")
            while True:
                prompt = input("User: ")
                if prompt.lower() == 'back':
                    break
                
                inputs = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], 
                    return_tensors="pt", 
                    add_generation_prompt=True
                ).to(args.device)
                
                with torch.no_grad():
                    outputs = model.generate(inputs, max_new_tokens=128, do_sample=True, temperature=0.8)
                
                response = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
                print(f"Model: {response}")


if __name__ == "__main__":
    main()
