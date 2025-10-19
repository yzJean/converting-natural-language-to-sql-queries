import os
import argparse
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
import wandb

from t5_utils import initialize_model, initialize_optimizer_and_scheduler, save_model, load_model_from_checkpoint, setup_wandb, finish_wandb, clean_generated_sql
from transformers import GenerationConfig
from load_data import load_t5_data, load_t5_data_curriculum
from utils import compute_metrics, save_queries_and_records

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
PAD_IDX = 0

def get_args():
    '''
    Arguments for training. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(description='T5 training loop')

    # Model hyperparameters
    parser.add_argument('--finetune', action='store_true', help="Whether to finetune T5 or not")

    # Training hyperparameters
    parser.add_argument('--optimizer_type', type=str, default="AdamW", choices=["AdamW"],
                        help="What optimizer to use")
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)  # Added weight decay for regularization
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                        help="Maximum gradient norm for gradient clipping (prevents exploding gradients)")

    parser.add_argument('--scheduler_type', type=str, default="cosine", choices=["none", "cosine", "linear"],
                        help="Whether to use a LR scheduler and what type to use if so")
    parser.add_argument('--num_warmup_epochs', type=int, default=0,
                        help="How many epochs to warm up the learning rate for if using a scheduler")
    parser.add_argument('--max_n_epochs', type=int, default=0,
                        help="How many epochs to train the model for")
    parser.add_argument('--patience_epochs', type=int, default=0,
                        help="If validation performance stops improving, how many epochs should we wait before stopping?")

    parser.add_argument('--use_wandb', action='store_true',
                        help="If set, we will use wandb to keep track of experiments")
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")

    # Data hyperparameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--test_batch_size', type=int, default=16)

    # Data augmentation and curriculum learning (for from-scratch training)
    parser.add_argument('--use_augmentation', action='store_true',
                        help="Apply data augmentation to training set (recommended for from-scratch)")
    parser.add_argument('--augmentation_factor', type=int, default=2,
                        help="How many augmented versions to create per example (1-5 recommended)")
    parser.add_argument('--use_curriculum', action='store_true',
                        help="Use curriculum learning (train on simple queries first)")
    parser.add_argument('--curriculum_stages', type=int, default=4,
                        help="Number of curriculum stages (2-6 recommended)")
    parser.add_argument('--epochs_per_stage', type=int, default=20,
                        help="How many epochs to train on each curriculum stage")

    args = parser.parse_args()
    return args

def train(args, model, train_loader, dev_loader, optimizer, scheduler):
    """Standard training loop (non-curriculum)"""
    best_f1 = -1
    epochs_since_improvement = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{args.experiment_name}_train_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{args.experiment_name}_train_dev.pkl')
    for epoch in range(args.max_n_epochs):
        tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
        print(f"Epoch {epoch}: Average train loss was {tr_loss}")

        print("Evaluating on dev set...")
        eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(args, model, dev_loader, gt_sql_path, model_sql_path, gt_record_path, model_record_path)
        print(f"Epoch {epoch}: Dev loss: {eval_loss}, Record F1: {record_f1}, Record EM: {record_em}, SQL EM: {sql_em}")
        print(f"Epoch {epoch}: {error_rate*100:.2f}% of the generated outputs led to SQL errors")

        if args.use_wandb:
            result_dict = {
                'train/loss' : tr_loss,
                'dev/loss' : eval_loss,
                'dev/record_f1' : record_f1,
                'dev/record_em' : record_em,
                'dev/sql_em' : sql_em,
                'dev/error_rate' : error_rate,
            }
            wandb.log(result_dict, step=epoch)

        if record_f1 > best_f1:
            best_f1 = record_f1
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        save_model(checkpoint_dir, model, best=False)
        if epochs_since_improvement == 0:
            save_model(checkpoint_dir, model, best=True)

        if epochs_since_improvement >= args.patience_epochs:
            print("Early stopping triggered.")
            break


def train_curriculum(args, model, stage_loaders, dev_loader, optimizer, scheduler):
    """
    Curriculum learning training loop
    Trains on progressively more complex data
    """
    best_f1 = -1
    epochs_since_improvement = 0
    global_epoch = 0

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')

    print(f"\n{'='*70}")
    print("CURRICULUM LEARNING TRAINING")
    print(f"{'='*70}")
    print(f"Total stages: {len(stage_loaders)}")
    print(f"Epochs per stage: {args.epochs_per_stage}")
    print(f"Total epochs: {len(stage_loaders) * args.epochs_per_stage}")
    print(f"{'='*70}\n")

    # Train on each curriculum stage
    for stage_idx, train_loader in enumerate(stage_loaders):
        print(f"\n{'='*70}")
        print(f"CURRICULUM STAGE {stage_idx + 1}/{len(stage_loaders)}")
        print(f"Training set size: {len(train_loader.dataset)} examples")
        print(f"{'='*70}\n")

        # Train for specified epochs on this stage
        for stage_epoch in range(args.epochs_per_stage):
            tr_loss = train_epoch(args, model, train_loader, optimizer, scheduler)
            print(f"Stage {stage_idx + 1}, Epoch {stage_epoch} (Global Epoch {global_epoch}): Train loss = {tr_loss:.4f}")
            model_sql_path = os.path.join(f'results/t5_{model_type}_{args.experiment_name}_stg{stage_idx}_ep{stage_epoch}_dev.sql')
            model_record_path = os.path.join(f'records/t5_{model_type}_{args.experiment_name}_stg{stage_idx}_ep{stage_epoch}_dev.pkl')

            # Evaluate every epoch for accurate best model tracking and early stopping
            print("Evaluating on dev set...")
            eval_loss, record_f1, record_em, sql_em, error_rate = eval_epoch(
                args, model, dev_loader, gt_sql_path, model_sql_path, gt_record_path, model_record_path
            )
            print(f"  Dev loss: {eval_loss:.4f}, Record F1: {record_f1:.4f}, "
                  f"Record EM: {record_em:.4f}, SQL EM: {sql_em:.4f}, Error: {error_rate*100:.2f}%")

            if args.use_wandb:
                result_dict = {
                    'train/loss': tr_loss,
                    'train/stage': stage_idx + 1,
                    'dev/loss': eval_loss,
                    'dev/record_f1': record_f1,
                    'dev/record_em': record_em,
                    'dev/sql_em': sql_em,
                    'dev/error_rate': error_rate,
                }
                wandb.log(result_dict, step=global_epoch)

            # Track best model
            if record_f1 > best_f1:
                best_f1 = record_f1
                epochs_since_improvement = 0
                save_model(checkpoint_dir, model, best=True)
                print(f"  ✓ New best F1: {best_f1:.4f}")
            else:
                epochs_since_improvement += 1

            # Save checkpoint at end of each stage
            if stage_epoch == args.epochs_per_stage - 1:
                save_model(checkpoint_dir, model, best=False)

            global_epoch += 1
            # Early stopping check
            if epochs_since_improvement >= args.patience_epochs:
                print(f"\nEarly stopping triggered after {global_epoch} epochs.")
                return

        print(f"\n✓ Completed Stage {stage_idx + 1}/{len(stage_loaders)}")
        print(f"  Best F1 so far: {best_f1:.4f}\n")

    print(f"\n{'='*70}")
    print(f"CURRICULUM TRAINING COMPLETE")
    print(f"Best F1 achieved: {best_f1:.4f}")
    print(f"{'='*70}\n")

def train_epoch(args, model, train_loader, optimizer, scheduler):
    model.train()
    total_loss = 0
    total_tokens = 0
    total_grad_norm = 0
    num_batches = 0
    criterion = nn.CrossEntropyLoss()

    for encoder_input, encoder_mask, decoder_input, decoder_targets, _ in tqdm(train_loader):
        optimizer.zero_grad()
        encoder_input = encoder_input.to(DEVICE)
        encoder_mask = encoder_mask.to(DEVICE)
        decoder_input = decoder_input.to(DEVICE)
        decoder_targets = decoder_targets.to(DEVICE)

        logits = model(
            input_ids=encoder_input,
            attention_mask=encoder_mask,
            decoder_input_ids=decoder_input,
        )['logits']

        # Distinguish non-padding tokens. It's a mask.
        non_pad = decoder_targets != PAD_IDX
        # Compute loss only on non-padding tokens
        loss = criterion(logits[non_pad], decoder_targets[non_pad])
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        # This computes the gradient norm BEFORE clipping, useful for monitoring
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

        optimizer.step()
        if scheduler is not None: 
            scheduler.step()

        with torch.no_grad():
            num_real_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_real_tokens
            total_tokens += num_real_tokens
            total_grad_norm += grad_norm.item()
            num_batches += 1

    avg_grad_norm = total_grad_norm / num_batches
    max_grad_norm = grad_norm.item() if num_batches > 0 else 0.0

    print(f"  Average gradient norm: {avg_grad_norm:.4f}")

    # Warn if gradients are consistently hitting the clip threshold
    if avg_grad_norm > args.max_grad_norm * 0.8:
        print(f"  ⚠️  Warning: Average gradient norm ({avg_grad_norm:.4f}) is close to clip threshold ({args.max_grad_norm})")
        print(f"     Consider: 1) Lower learning rate, 2) Increase max_grad_norm, or 3) Check for training instability")
    return total_loss / total_tokens

# Evaluation loop for validation/dev set
def eval_epoch(args, model, dev_loader, gt_sql_path, model_sql_path, gt_record_path, model_record_path):
    '''
    You must implement the evaluation loop to be using during training. We recommend keeping track
    of the model loss on the SQL queries, the metrics compute_metrics returns (save_queries_and_records should be helpful)
    and the model's syntax error rate. 

    To compute non-loss metrics, you will need to perform generation with the model. Greedy decoding or beam search
    should both provide good results. If you find that this component of evaluation takes too long with your compute,
    we found the cross-entropy loss (in the evaluation set) to be well (albeit imperfectly) correlated with F1 performance.
    '''
    model.eval()
    total_loss = 0
    total_tokens = 0
    criterion = nn.CrossEntropyLoss()

    generated_queries = []

    with torch.no_grad():
        for encoder_input, encoder_mask, decoder_input, decoder_targets, initial_decoder_input in tqdm(dev_loader):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            decoder_input = decoder_input.to(DEVICE)
            decoder_targets = decoder_targets.to(DEVICE)
            initial_decoder_input = initial_decoder_input.to(DEVICE)

            # Compute loss
            logits = model(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                decoder_input_ids=decoder_input,
            )['logits']

            # Distinguish non-padding tokens. It's a mask.
            non_pad = decoder_targets != PAD_IDX
            loss = criterion(logits[non_pad], decoder_targets[non_pad])

            num_tokens = torch.sum(non_pad).item()
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

            # Use greedy decoding during training for speed (5× faster than beam search)
            # Greedy: num_beams =1; Beam search: num_beams > 1
            generated = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_length=512,
                num_beams=1,
                decoder_start_token_id=initial_decoder_input
            )

            # Batch decode generated tokens to SQL strings (more efficient than loop)
            decoded_queries = dev_loader.dataset.tokenizer.batch_decode(generated, skip_special_tokens=True)

            # Clean the generated SQL to fix common T5 tokenization issues
            cleaned_queries = [clean_generated_sql(query) for query in decoded_queries]
            generated_queries.extend(cleaned_queries)

    # Save generated queries and compute records
    save_queries_and_records(generated_queries, model_sql_path, model_record_path)
    print(f"Evaluation on dev complete. Results saved to {model_sql_path} and {model_record_path}")

    sql_em, record_em, record_f1, error_msgs = compute_metrics(
        gt_sql_path, model_sql_path, gt_record_path, model_record_path
    )

    # Save error messages to a log file with query indices
    base_name = os.path.splitext(os.path.basename(model_sql_path))[0]
    error_msgs_path = os.path.join('results', f'{base_name}_log.txt')
    with open(error_msgs_path, 'w') as f:
        for i, msg in enumerate(error_msgs):
            if msg:  # Only log non-empty error messages
                f.write(f"Query {i}: {msg}\n")
    print(f"Error messages saved to {error_msgs_path}")

    # Calculate error rate (proportion of queries that led to SQL errors)
    error_count = sum(1 for msg in error_msgs if msg != "")
    error_rate = error_count / len(error_msgs) if len(error_msgs) > 0 else 0

    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0

    return avg_loss, record_f1, record_em, sql_em, error_rate

def test_inference(args, model, test_loader, model_sql_path, model_record_path):
    '''
    You must implement inference to compute your model's generated SQL queries and its associated 
    database records. Implementation should be very similar to eval_epoch.
    '''
    model.eval()
    generated_queries = []

    with torch.no_grad():
        for encoder_input, encoder_mask, initial_decoder_input in tqdm(test_loader):
            encoder_input = encoder_input.to(DEVICE)
            encoder_mask = encoder_mask.to(DEVICE)
            initial_decoder_input = initial_decoder_input.to(DEVICE)

            # Generate SQL queries using the model
            # For test inference, use beam search (num_beams > 1) for better quality
            generated = model.generate(
                input_ids=encoder_input,
                attention_mask=encoder_mask,
                max_length=512,
                num_beams=5,
                early_stopping=True,
                length_penalty=1.0,
                decoder_start_token_id=initial_decoder_input
            )

            # Batch decode generated tokens to SQL strings (more efficient than loop)
            decoded_queries = test_loader.dataset.tokenizer.batch_decode(generated, skip_special_tokens=True)

            # Clean the generated SQL to fix common T5 tokenization issues
            cleaned_queries = [clean_generated_sql(query) for query in decoded_queries]
            generated_queries.extend(cleaned_queries)

    # Save generated queries and compute records
    save_queries_and_records(generated_queries, model_sql_path, model_record_path)
    print(f"Test inference complete. Results saved to {model_sql_path} and {model_record_path}")

############# Task 1 & Task 2 #############

def main():
    # Get key arguments
    args = get_args()

    # Setup W&B with error handling
    if args.use_wandb:
        try:
            setup_wandb(args)
        except Exception as e:
            print(f"Warning: W&B setup failed: {e}")
            print("Continuing without W&B...")
            args.use_wandb = False

    # Print configuration
    print(f"\n{'='*70}")
    print("TRAINING CONFIGURATION")
    print(f"{'='*70}")
    print(f"Mode: {'Fine-tuning' if args.finetune else 'Training from scratch'}")
    print(f"Data Augmentation: {'Enabled' if args.use_augmentation else 'Disabled'}")
    if args.use_augmentation:
        print(f"  Augmentation factor: {args.augmentation_factor}x")
    print(f"Curriculum Learning: {'Enabled' if args.use_curriculum else 'Disabled'}")
    if args.use_curriculum:
        print(f"  Curriculum stages: {args.curriculum_stages}")
        print(f"  Epochs per stage: {args.epochs_per_stage}")
    print(f"Max epochs: {args.max_n_epochs if not args.use_curriculum else args.curriculum_stages * args.epochs_per_stage}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"{'='*70}\n")

    # Load the data and the model based on configuration
    if args.use_curriculum:
        # Use curriculum learning with optional augmentation
        stage_loaders, dev_loader, test_loader, vocab_size = load_t5_data_curriculum(
            args.batch_size, args.test_batch_size,
            num_stages=args.curriculum_stages,
            use_augmentation=args.use_augmentation,
            augmentation_factor=args.augmentation_factor
        )
        train_loader_for_optimizer = stage_loaders[0]  # Use first stage for optimizer init
    else:
        # Standard training with optional augmentation
        train_loader, dev_loader, test_loader, vocab_size = load_t5_data(
            args.batch_size, args.test_batch_size,
            use_augmentation=args.use_augmentation,
            augmentation_factor=args.augmentation_factor
        )
        train_loader_for_optimizer = train_loader

    model = initialize_model(args, vocab_size)
    optimizer, scheduler = initialize_optimizer_and_scheduler(args, model, len(train_loader_for_optimizer))

    # Train based on mode
    print("Starting training...")
    if args.use_curriculum:
        train_curriculum(args, model, stage_loaders, dev_loader, optimizer, scheduler)
    else:
        train(args, model, train_loader, dev_loader, optimizer, scheduler)

    # Evaluate
    print("Starting evaluation on trained model with dev set...")
    model = load_model_from_checkpoint(args, best=True, vocab_size=vocab_size)
    model.eval()

    # Dev set
    experiment_name = args.experiment_name
    model_type = 'ft' if args.finetune else 'scr'
    gt_sql_path = os.path.join(f'data/dev.sql')
    gt_record_path = os.path.join(f'records/ground_truth_dev.pkl')
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_dev.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_dev.pkl')
    dev_loss, dev_record_f1, dev_record_em, dev_sql_em, dev_error_rate = eval_epoch(args, model, dev_loader, gt_sql_path, model_sql_path, gt_record_path, model_record_path)
    print(f"Dev set results: Loss: {dev_loss}, Record F1: {dev_record_f1}, Record EM: {dev_record_em}, SQL EM: {dev_sql_em}")
    print(f"Dev set results: {dev_error_rate*100:.2f}% of the generated outputs led to SQL errors")

    # Test set
    model_sql_path = os.path.join(f'results/t5_{model_type}_{experiment_name}_test.sql')
    model_record_path = os.path.join(f'records/t5_{model_type}_{experiment_name}_test.pkl')
    test_inference(args, model, test_loader, model_sql_path, model_record_path)

    # Finish W&B run with error handling
    if args.use_wandb:
        try:
            finish_wandb()
        except Exception as e:
            print(f"Warning: W&B finish failed: {e}")

    print("Training complete!")
    return

if __name__ == "__main__":
    main()
