import os
import re

import torch

import transformers
from transformers import T5ForConditionalGeneration, T5Config
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
import wandb

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def clean_generated_sql(sql_query):
    """
    Clean and fix common issues in T5-generated SQL queries.

    This primarily handles:
    - Extra whitespace normalization
    - Redundant conditions like "1 = 1"
    - Spacing around operators
    - Comma spacing in FROM clauses

    Note: We do NOT add SQL keywords as special tokens because they cause
    substring matching issues (e.g., "airport" contains "OR", "DISTINCT" contains "IN").

    Args:
        sql_query (str): Raw SQL query from T5 model

    Returns:
        str: Cleaned SQL query
    """
    sql = sql_query.strip()

    # Normalize whitespace (remove extra spaces)
    sql = ' '.join(sql.split())

    # Fix obvious syntax errors:
    # 1. Remove redundant "1 = 1" conditions (these add no information)
    sql = re.sub(r'\s+AND\s+1\s*=\s*1\s*', ' ', sql, flags=re.IGNORECASE)
    sql = re.sub(r'\s+OR\s+1\s*=\s*1\s*', ' ', sql, flags=re.IGNORECASE)
    sql = re.sub(r'\(\s*1\s*=\s*1\s*\)', '', sql)

    # 2. Fix spacing around operators
    sql = re.sub(r'\s*(<|>|=|!)\s*(=)\s*', r' \1\2 ', sql)  # Fix <= >= != ==
    sql = re.sub(r'\s+(<|>)\s+', r' \1 ', sql)  # Fix < >

    # 3. Remove duplicate consecutive AND/OR
    sql = re.sub(r'\s+AND\s+AND\s+', ' AND ', sql, flags=re.IGNORECASE)
    sql = re.sub(r'\s+OR\s+OR\s+', ' OR ', sql, flags=re.IGNORECASE)

    # 4. Fix comma spacing in FROM clause
    sql = re.sub(r',\s*', ', ', sql)  # Ensure one space after comma

    # 5. Normalize whitespace again after all replacements
    sql = ' '.join(sql.split())
    # Balance parentheses
    open_count = sql.count('(')
    close_count = sql.count(')')
    if open_count > close_count:
        sql += ')' * (open_count - close_count)

    return sql

def setup_wandb(args):
    """
    Initialize Weights & Biases for experiment tracking and logging.

    This function sets up W&B to track:
    - Training/validation losses
    - Evaluation metrics (Record F1, Record EM, SQL EM, Error Rate)
    - Model checkpoints
    - Hyperparameters

    Args:
        args: Argument namespace containing experiment configuration
    """
    # Login to W&B (you can also do this once via terminal: wandb login)
    # wandb.login()  # Uncomment if you haven't logged in via terminal

    # Initialize W&B project
    wandb.init(
        project="CSE5525_HW3_Text2SQL",
        name=args.experiment_name,
        config={
            # Model configuration
            "model_name": "google-t5/t5-small",
            "finetune": args.finetune,
            "training_mode": "fine-tuning" if args.finetune else "from-scratch",

            # Optimization hyperparameters
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "optimizer_type": args.optimizer_type,
            "scheduler_type": args.scheduler_type,
            "num_warmup_epochs": args.num_warmup_epochs,

            # Training hyperparameters
            "max_n_epochs": args.max_n_epochs,
            "patience_epochs": args.patience_epochs,
            "batch_size": args.batch_size,
            "test_batch_size": args.test_batch_size,

            # Hardware
            "device": str(DEVICE),
        },
        tags=["t5-small", "text-to-sql", "fine-tuning" if args.finetune else "from-scratch"],
        notes=f"Training T5 for text-to-SQL conversion ({'fine-tuning' if args.finetune else 'from scratch'})"
    )

    # Optional: Watch model gradients and parameters
    # wandb.watch(model, log="all", log_freq=100)  # Call this after model initialization

    print(f"✓ W&B initialized: Project 'CSE5525_HW3_Text2SQL', Run '{args.experiment_name}'")
    print(f"  View at: {wandb.run.get_url()}")

def finish_wandb():
    """
    Finish the W&B run and save all data.
    Call this at the end of training.
    """
    wandb.finish()
    print("✓ W&B run finished and data saved")

def initialize_model(args, vocab_size=None):
    '''
    Helper function to initialize the model. You should be either finetuning
    the pretrained model associated with the 'google-t5/t5-small' checkpoint
    or training a T5 model initialized with the 'google-t5/t5-small' config
    from scratch.

    Args:
        args: Argument namespace containing experiment configuration
        vocab_size: Size of the tokenizer vocabulary (including any added tokens).
                   If None, uses the default T5 vocabulary size.
    '''
    if args.finetune:
        # Load pretrained T5-small model for finetuning
        model = T5ForConditionalGeneration.from_pretrained('google-t5/t5-small')
        print("Loaded pretrained T5-small model for finetuning")
    else:
        # Initialize T5 from scratch with the same config
        config = T5Config.from_pretrained('google-t5/t5-small')
        model = T5ForConditionalGeneration(config)
        print("Initialized T5-small model from scratch")

    # Resize model embeddings to account for new SQL tokens
    # This is critical when we add new tokens to the tokenizer
    if vocab_size is not None:
        original_vocab_size = model.config.vocab_size
        if vocab_size > original_vocab_size:
            model.resize_token_embeddings(vocab_size)
            print(f"Resized model embeddings from {original_vocab_size} to {vocab_size} to accommodate SQL tokens")

    model = model.to(DEVICE)
    return model

def mkdir(dirpath):
    if not os.path.exists(dirpath):
        try:
            os.makedirs(dirpath)
        except FileExistsError:
            pass

def save_model(checkpoint_dir, model, best):
    # Save model checkpoint to be able to load the model later
    mkdir(checkpoint_dir)

    if best:
        save_path = os.path.join(checkpoint_dir, 'best_model.pt')
    else:
        save_path = os.path.join(checkpoint_dir, 'last_model.pt')

    torch.save({
        'model_state_dict': model.state_dict(),
    }, save_path)

    print(f"Model saved to {save_path}")

def load_model_from_checkpoint(args, best, vocab_size=None):
    # Load model from a checkpoint
    model = initialize_model(args, vocab_size)

    model_type = 'ft' if args.finetune else 'scr'
    checkpoint_dir = os.path.join('checkpoints', f'{model_type}_experiments', args.experiment_name)

    if best:
        checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pt')
    else:
        checkpoint_path = os.path.join(checkpoint_dir, 'last_model.pt')

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"Model loaded from {checkpoint_path}")
    return model

def initialize_optimizer_and_scheduler(args, model, epoch_length):
    optimizer = initialize_optimizer(args, model)
    scheduler = initialize_scheduler(args, optimizer, epoch_length)
    return optimizer, scheduler

def initialize_optimizer(args, model):
    decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters() if (n in decay_parameters and p.requires_grad)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if (n not in decay_parameters and p.requires_grad)
            ],
            "weight_decay": 0.0,
        },
    ]

    if args.optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, lr=args.learning_rate, eps=1e-8, betas=(0.9, 0.999)
        )
    else:
        pass

    return optimizer

def initialize_scheduler(args, optimizer, epoch_length):
    num_training_steps = epoch_length * args.max_n_epochs
    num_warmup_steps = epoch_length * args.num_warmup_epochs

    if args.scheduler_type == "none":
        return None
    elif args.scheduler_type == "cosine":
        return transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    elif args.scheduler_type == "linear":
        return transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    else:
        raise NotImplementedError

def get_parameter_names(model, forbidden_layer_types):
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    # Add model specific parameters (defined with nn.Parameter) since they are not in any child.
    result += list(model._parameters.keys())
    return result

