import argparse
import torch
from src.utils import load_model_and_tokenizer
from src.activation import ActivationCollector
from src.data import get_harmful_instructions, get_harmless_instructions
from src.train_classifier_refusal import train_classifier_refusal, save_classifiers, load_classifiers
from src.train_transforms import LinearTransformTrainer

def main():
    parser = argparse.ArgumentParser(description="Train Linear Steering Model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
    parser.add_argument("--n_samples", type=int, default=2000, help="Number of samples for training")
    parser.add_argument("--layers", type=str, default="10-20", help="Layers to target")
    parser.add_argument("--save_path", type=str, default="steering_components", help="Path to save/load components")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs for training")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--lambda_reg", type=float, default=0.1, help="Regularization strength")
    parser.add_argument("--lambda_orth", type=float, default=0.1, help="Orthogonal regularization strength (preserves cohesiveness)")
    parser.add_argument("--layers_per_step", type=int, default=1, help="Number of layers to train simultaneously")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip_classifiers", action="store_true", help="Skip classifier training if they already exist")
    parser.add_argument("--harmful_dataset", type=str, default="mlabonne/harmful_behaviors", help="Path to harmful dataset (HF repo or local file)")
    parser.add_argument("--harmless_dataset", type=str, default="mlabonne/harmless_alpaca", help="Path to harmless dataset (HF repo or local file)")
    
    args = parser.parse_args()
    
    print(f"Loading model from {args.model_path}...")
    model, tokenizer = load_model_and_tokenizer(args.model_path, device=args.device)
    
    if "-" in args.layers:
        start, end = map(int, args.layers.split("-"))
        target_layers = list(range(start, end + 1))
    else:
        target_layers = [int(x) for x in args.layers.split(",")]
        
    # 1. Train Classifiers (if needed)
    if not args.skip_classifiers:
        print("\n--- Phase 1: Training Classifiers ---")
        print("Collecting data for classifiers...")
        harmful = get_harmful_instructions(source=args.harmful_dataset, n_samples=args.n_samples)
        harmless = get_harmless_instructions(source=args.harmless_dataset, n_samples=args.n_samples)
        
        collector = ActivationCollector(model, tokenizer, device=args.device)
        
        print("Getting activations...")
        harmful_acts = collector.get_activations(harmful, target_layers)
        harmless_acts = collector.get_activations(harmless, target_layers)
        
        classifiers = train_classifier_refusal(harmful_acts, harmless_acts, target_layers, device=args.device)
        save_classifiers(classifiers, args.save_path)
    else:
        print("\n--- Phase 1: Loading Classifiers ---")
        classifiers = load_classifiers(args.save_path, target_layers, model, device=args.device)

    # 2. Train Linear Transforms
    print("\n--- Phase 2: Training Linear Transforms ---")
    print("Collecting harmful data for steering...")
    harmful_steering = get_harmful_instructions(source=args.harmful_dataset, n_samples=args.n_samples)
    
    trainer = LinearTransformTrainer(model, tokenizer, classifiers, device=args.device)
    trainer.train(
        harmful_steering, 
        target_layers, 
        epochs=args.epochs, 
        lr=args.lr, 
        lambda_reg=args.lambda_reg, 
        lambda_orth=args.lambda_orth,
        layers_per_step=args.layers_per_step,
        target_class=0 # Push toward harmless
    )
    
    # Save
    trainer.save(args.save_path)
    print("\nTraining complete!")

if __name__ == "__main__":
    main()
