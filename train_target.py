"""
Target-Driven Steering Training Script

This script trains steering matrices using target output pairs instead of harmful prompts.
The model is steered to produce specific desired outputs by backpropagating from target tokens.
"""

import argparse
import torch
from src.utils import load_model_and_tokenizer
from src.activation import ActivationCollector
from src.target_steering import TargetActivationCollector, load_target_file
from src.data import get_harmless_instructions
from src.train_classifier_target import train_classifier_target
from src.train_classifier_refusal import save_classifiers, load_classifiers
from src.train_transforms import LinearTransformTrainer

def main():
    parser = argparse.ArgumentParser(description="Train Target-Driven Steering Model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--target_file", type=str, required=True, 
                        help="Path to target outputs file (JSON or tab-separated)")
    parser.add_argument("--layers", type=str, default="10-20", help="Layers to target (e.g., '10-20' or '10,15,20')")
    parser.add_argument("--save_path", type=str, default="target_steering_components", 
                        help="Path to save/load components")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs for steering training")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--lambda_reg", type=float, default=0.1, help="Regularization strength")
    parser.add_argument("--lambda_orth", type=float, default=0.1, 
                        help="Orthogonal regularization strength (preserves coherence)")
    parser.add_argument("--layers_per_step", type=int, default=1, 
                        help="Number of layers to train simultaneously")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip_classifiers", action="store_true", 
                        help="Skip classifier training if they already exist")
    parser.add_argument("--harmless_dataset", type=str, default="mlabonne/harmless_alpaca", 
                        help="Path to harmless dataset for classifier training")
    parser.add_argument("--n_harmless", type=int, default=500, 
                        help="Number of harmless samples for classifier")
    
    args = parser.parse_args()
    
    print(f"Loading model from {args.model_path}...")
    model, tokenizer = load_model_and_tokenizer(args.model_path, device=args.device)
    
    # Parse layers
    if "-" in args.layers:
        start, end = map(int, args.layers.split("-"))
        target_layers = list(range(start, end + 1))
    else:
        target_layers = [int(x) for x in args.layers.split(",")]
    
    print(f"Target layers: {target_layers}")
    
    # Load target pairs
    print(f"\nLoading target outputs from {args.target_file}...")
    target_pairs = load_target_file(args.target_file)
    print(f"Loaded {len(target_pairs)} prompt/completion pairs")
    
    # ============================================
    # Phase 1: Train Classifiers
    # ============================================
    # We train classifiers to distinguish between:
    # - Target activations (what we WANT the model to produce)
    # - Harmless activations (baseline behavior)
    # 
    # The classifier learns what "target-like" activations look like,
    # and the steering matrix then transforms normal activations toward them.
    
    if not args.skip_classifiers:
        print("\n" + "="*50)
        print("Phase 1: Training Classifiers")
        print("="*50)
        
        # Collect target activations using teacher forcing
        print(f"\nCollecting target activations...")
        target_collector = TargetActivationCollector(model, tokenizer, device=args.device)
        
        target_acts = target_collector.get_target_activations(target_pairs, layers=target_layers)
        
        print(f"Target activations collected for {len(target_acts)} layers")
        for layer_idx, acts in target_acts.items():
            print(f"  Layer {layer_idx}: {acts.shape}")
        
        # Collect harmless activations (baseline)
        print("\nCollecting harmless (baseline) activations...")
        harmless = get_harmless_instructions(source=args.harmless_dataset, n_samples=args.n_harmless)
        collector = ActivationCollector(model, tokenizer, device=args.device)
        harmless_acts = collector.get_activations(harmless, target_layers)
        
        print(f"Harmless activations collected")
        for layer_idx, acts in harmless_acts.items():
            print(f"  Layer {layer_idx}: {acts.shape}")
        
        # Train classifiers: Target = 1, Harmless = 0
        # Note: We're training to classify "target-like" vs "baseline"
        # The steering will then push activations toward "target-like"
        print("\nTraining classifiers (Target=1, Harmless=0)...")
        classifiers = train_classifier_target(target_acts, harmless_acts, target_layers, device=args.device)
        save_classifiers(classifiers, args.save_path)
        
    else:
        print("\n" + "="*50)
        print("Phase 1: Loading Existing Classifiers")
        print("="*50)
        classifiers = load_classifiers(args.save_path, target_layers, model, device=args.device)
    
    # ============================================
    # Phase 2: Train Linear Transforms
    # ============================================
    print("\n" + "="*50)
    print("Phase 2: Training Linear Transforms")
    print("="*50)
    
    # For steering, we run the model on the prompts (without the target completions)
    # and train the transform to push activations toward "target-like" states
    
    # Extract just the prompts
    steering_prompts = [prompt for prompt, _ in target_pairs]
    print(f"Training steering on {len(steering_prompts)} prompts...")
    
    trainer = LinearTransformTrainer(model, tokenizer, classifiers, device=args.device)
    trainer.train(
        steering_prompts,
        target_layers,
        epochs=args.epochs,
        lr=args.lr,
        lambda_reg=args.lambda_reg,
        lambda_orth=args.lambda_orth,
        layers_per_step=args.layers_per_step,
        target_class=1  # Push toward target outputs (class 1)
    )
    
    # Save everything
    trainer.save(args.save_path)
    
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)
    print(f"Components saved to: {args.save_path}")
    print(f"\nTo use the trained steering, run:")
    print(f"  python inference.py --model_path {args.model_path} --steering_path {args.save_path}")


if __name__ == "__main__":
    main()
