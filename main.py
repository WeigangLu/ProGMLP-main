import torch
from  teacher_trainer import train_teacher
from student_trainer import train_student
import config
import numpy as np
import utils
from graph import get_dataset
import os
import json

def main():
    # Parse command line arguments
    args = config.args
    device = torch.device('cuda:{}'.format(args.device_id) if torch.cuda.is_available() else 'cpu')

    # Load dataset
    g = get_dataset(args.dataset)
    
    # Train Teacher model
    teacher_results = None
    if args.training_mode in ("T", "T+S"):
        teacher_results = train_teacher(g, args)
        # Log results
        utils.log_results(teacher_results, args, is_teacher=True)
        
    if args.training_mode in ("T+S", "S"):
        teacher_logits_list = []
        for i in range(args.runs):
            exp_name = f"{args.dataset}/{args.teacher}/RUN{i+1}"
            if not os.path.exists(f"pretrain/{exp_name}/out_teacher.npz"):
                with open("./param.json", 'r') as f:
                    default_params = json.load(f)
                    args.dropout = default_params["teacher"][args.dataset][args.teacher]["dropout"]
                    args.learning_rate = default_params["teacher"][args.dataset][args.teacher]["learning_rate"]
                    args.wd = default_params["teacher"][args.dataset][args.teacher]["wd"]
                    args.hid_dim = default_params["teacher"][args.dataset][args.teacher]["hid_dim"]
                teacher_results = train_teacher(g, args)
                
            teacher_logits = np.load(f"pretrain/{exp_name}/out_teacher.npz")["arr_0"]
            torch_tensor = torch.from_numpy(teacher_logits).to(device)
            teacher_logits_list.append(torch_tensor)
        
        # Train the student model
        args.batch_size = g.num_nodes
        student_results = train_student(g, args, teacher_logits_list)
        
        # Log results
        utils.log_results(student_results, args, is_teacher=False)

if __name__ == "__main__":
    main()