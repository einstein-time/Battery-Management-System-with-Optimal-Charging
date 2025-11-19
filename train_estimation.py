"""
Train SOC/SOH estimation models.

Example usage:
    python train_estimation.py --model lstm --epochs 100 --device cuda
"""

import argparse
import torch
from torch.utils.data import DataLoader

from battery_rl_system.estimation.soc_estimator import LSTMSOCEstimator, CNNLSTMSOCEstimator
from battery_rl_system.estimation.soh_predictor import TransformerSOHPredictor
from battery_rl_system.data.nasa_loader import NASABatteryDataset
from battery_rl_system.training.estimation_trainer import EstimationTrainer
from battery_rl_system.utils.logger import Logger


def parse_args():
    parser = argparse.ArgumentParser(description='Train state estimation models')
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'cnn_lstm', 'transformer'],
                       help='Model architecture')
    parser.add_argument('--task', type=str, default='soc', choices=['soc', 'soh'],
                       help='Estimation task (SOC or SOH)')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--save_dir', type=str, default='./checkpoints/estimation', help='Save directory')
    return parser.parse_args()


def main():
    args = parse_args()

    # Create datasets
    print("Loading datasets...")
    train_dataset = NASABatteryDataset(args.data_dir, sequence_length=50, train=True)
    val_dataset = NASABatteryDataset(args.data_dir, sequence_length=50, train=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # Create model
    print(f"Creating {args.model} model...")

    if args.model == 'lstm':
        model = LSTMSOCEstimator(input_dim=4, hidden_dim=128, num_layers=2)
    elif args.model == 'cnn_lstm':
        model = CNNLSTMSOCEstimator(input_dim=4)
    elif args.model == 'transformer':
        model = TransformerSOHPredictor(input_dim=4, d_model=256, nhead=8)

    model = model.to(args.device)

    # Create optimizer and criterion
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.MSELoss()

    # Create trainer
    logger = Logger(log_dir=args.save_dir)
    trainer = EstimationTrainer(model, train_loader, val_loader, optimizer, criterion, args.device, logger)

    # Train
    print(f"Training {args.model} for {args.epochs} epochs...")
    results = trainer.train(num_epochs=args.epochs, save_dir=args.save_dir)

    print(f"\nTraining completed! Best val loss: {results['best_val_loss']:.4f}")


if __name__ == '__main__':
    main()
