import argparse
import torch

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='cora', help='Dataset name')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch Size')
    parser.add_argument('--epochs', type=int, default=500, help='Training Epochs')
    parser.add_argument('--patience', type=int, default=50, help='Patience')
    parser.add_argument('--device_id', type=int, default=0, help='GPU Device')
    parser.add_argument('--runs', type=int, default=10, help='Experiment Runs')
    
    parser.add_argument('--learning_rate', type=float, default=0.01, help='Learning Rate')
    parser.add_argument('--wd', type=float, default=5e-4, help='Weight Decay Rate')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout Rate')
    parser.add_argument('--hid_dim', type=int, default=64, help='Model type')
     
    parser.add_argument('--teacher', type=str, default='GCN', help='Teacher Model type')
    parser.add_argument('--student', type=str, default='ProGMLP', help='Student Model type')
    parser.add_argument('--student_number', type=int, default=3, help='Number of Student Models')
   
    parser.add_argument('--training_mode', type=str, default="S", help='Training Mode [T+S, S, T]')
    
    parser.add_argument('--alpha', type=float, default=0.5, help='A weighting factor that balances the distillation loss and the standard cross-entropy loss.')
    parser.add_argument('--beta', type=float, default=0.8, help=' A factor that increases the weight of the loss for later models in the sequence, encouraging more accurate predictions.')
    parser.add_argument('--conf_tau', type=float, default=0.9, help='Confidence Threshold for Student Models')
    parser.add_argument('--T_budget', type=float, default=0.1, help='Inference Time Budget for Student Models')
    parser.add_argument('--initial_lam_base', type=float, default=0.1, help='Initial Lamda Base for Student Models')
    parser.add_argument('--tau', type=float, default=0.01, help='Threshold for lambda')
    parser.add_argument('--gamma', type=float, default=0.01, help='Adjustment factor for lambda')
   

    # Add other arguments as necessary
    return parser.parse_args()

args = parse_arguments()
if args.device_id >= 0:
    device = f'cuda:{args.device_id}' if torch.cuda.is_available() else 'cpu'
else:
    device = 'cpu'
device = torch.device(device)
