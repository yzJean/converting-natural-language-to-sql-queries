"""
Script to calculate data statistics AFTER pre-processing for the assignment report.
This follows the current implementation in train_t5.py and load_data.py.

Based on the run commands:
1. Fine-tuning: No augmentation, no curriculum
2. Training from scratch: augmentation_factor=3, curriculum_stages=4
"""

import os
from transformers import T5TokenizerFast
from data_augmentation import SQLDataAugmenter, create_curriculum_stages

def load_lines(path):
    """Load lines from a file"""
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def calculate_statistics_after_preprocessing():
    """Calculate statistics after pre-processing for both scenarios"""
    
    # Initialize T5 tokenizer
    tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
    
    # Add SQL comparison operators (as done in T5Dataset.__init__)
    sql_operators = ['_<', '_>', '_<=', '_>=', '_=', '_!=', '_<>']
    new_tokens = [token for token in sql_operators if token not in tokenizer.get_vocab()]
    if new_tokens:
        num_added = tokenizer.add_tokens(new_tokens)
        print(f"Added {num_added} SQL comparison operator tokens to vocabulary")
        print(f"New vocab size: {len(tokenizer)}")
    
    data_folder = 'data'
    
    # Load original training data
    train_nl = load_lines(os.path.join(data_folder, 'train.nl'))
    train_sql = load_lines(os.path.join(data_folder, 'train.sql'))
    
    # Load dev data (same for both scenarios)
    dev_nl = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_sql = load_lines(os.path.join(data_folder, 'dev.sql'))
    
    print("\n" + "="*70)
    print("SCENARIO 1: T5 FINE-TUNING (No augmentation, No curriculum)")
    print("="*70)
    
    # For fine-tuning: use original data (no augmentation)
    ft_train_nl = train_nl
    ft_train_sql = train_sql
    
    calculate_and_print_stats("Fine-tuning - Train", ft_train_nl, ft_train_sql, tokenizer)
    calculate_and_print_stats("Fine-tuning - Dev", dev_nl, dev_sql, tokenizer)
    
    print("\n" + "="*70)
    print("SCENARIO 2: T5 FROM SCRATCH (augmentation_factor=3, curriculum_stages=4)")
    print("="*70)
    
    # For training from scratch: apply augmentation first
    print("\nApplying data augmentation (factor=3)...")
    augmenter = SQLDataAugmenter(seed=42)
    scr_train_nl, scr_train_sql = augmenter.augment_dataset(
        train_nl, train_sql,
        augmentation_factor=3
    )
    
    print(f"After augmentation: {len(scr_train_nl)} training examples")
    
    # Then create curriculum stages
    print("\nCreating curriculum stages (4 stages)...")
    curriculum_stages = create_curriculum_stages(scr_train_nl, scr_train_sql, num_stages=4)
    
    # The final stage contains all augmented data
    final_stage_nl, final_stage_sql = curriculum_stages[-1]
    print(f"Final curriculum stage: {len(final_stage_nl)} examples")
    
    calculate_and_print_stats("From Scratch - Train (Final Stage)", final_stage_nl, final_stage_sql, tokenizer)
    calculate_and_print_stats("From Scratch - Dev", dev_nl, dev_sql, tokenizer)
    
    # Print LaTeX table format
    print("\n" + "="*70)
    print("LATEX TABLE FORMAT")
    print("="*70)
    
    # Calculate stats for LaTeX table
    ft_stats = get_stats("Fine-tuning - Train", ft_train_nl, ft_train_sql, tokenizer)
    ft_dev_stats = get_stats("Fine-tuning - Dev", dev_nl, dev_sql, tokenizer)
    scr_stats = get_stats("From Scratch - Train", final_stage_nl, final_stage_sql, tokenizer)
    scr_dev_stats = get_stats("From Scratch - Dev", dev_nl, dev_sql, tokenizer)
    
    print("\\begin{table}[h!]")
    print("\\centering")
    print("\\begin{tabular}{lcc}")
    print("\\toprule")
    print("Statistics Name & Train & Dev \\\\")
    print("\\midrule")
    print("\\multicolumn{3}{l}{\\textbf{T5 fine-tuning}} \\\\")
    print(f"Number of examples & {ft_stats['num_examples']} & {ft_dev_stats['num_examples']} \\\\")
    print(f"Mean sentence length & {ft_stats['mean_nl_length']:.2f}& {ft_dev_stats['mean_nl_length']:.2f} \\\\")
    print(f"Mean SQL query length & {ft_stats['mean_sql_length']:.2f}& {ft_dev_stats['mean_sql_length']:.2f}  \\\\")
    print(f"Vocabulary size (natural language)& {ft_stats['nl_vocab_size']}& {ft_dev_stats['nl_vocab_size']}  \\\\")
    print(f"Vocabulary size (SQL)& {ft_stats['sql_vocab_size']}& {ft_dev_stats['sql_vocab_size']}  \\\\")
    print(f"Tokenizer vocab size & {ft_stats['tokenizer_vocab_size']} & {ft_dev_stats['tokenizer_vocab_size']} \\\\")
    print("\\midrule")
    print("\\multicolumn{3}{l}{\\textbf{T5 from scratch}} \\\\")
    print(f"Number of examples & {scr_stats['num_examples']} & {scr_dev_stats['num_examples']} \\\\")
    print(f"Mean sentence length & {scr_stats['mean_nl_length']:.2f}& {scr_dev_stats['mean_nl_length']:.2f} \\\\")
    print(f"Mean SQL query length & {scr_stats['mean_sql_length']:.2f}& {scr_dev_stats['mean_sql_length']:.2f}  \\\\")
    print(f"Vocabulary size (natural language)& {scr_stats['nl_vocab_size']}& {scr_dev_stats['nl_vocab_size']}  \\\\")
    print(f"Vocabulary size (SQL)& {scr_stats['sql_vocab_size']}& {scr_dev_stats['sql_vocab_size']}  \\\\")
    print(f"Tokenizer vocab size & {scr_stats['tokenizer_vocab_size']} & {scr_dev_stats['tokenizer_vocab_size']} \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\caption{Data statistics after pre-processing.}")
    print("\\label{tab:data_stats_after}")
    print("\\end{table}")

def get_stats(label, nl_queries, sql_queries, tokenizer):
    """Get statistics dictionary"""
    # Number of examples
    num_examples = len(nl_queries)
    
    # Tokenize all natural language queries
    nl_tokens = [tokenizer.encode(nl, add_special_tokens=False) for nl in nl_queries]
    nl_lengths = [len(tokens) for tokens in nl_tokens]
    mean_nl_length = sum(nl_lengths) / len(nl_lengths)
    
    # Tokenize all SQL queries
    sql_tokens = [tokenizer.encode(sql, add_special_tokens=False) for sql in sql_queries]
    sql_lengths = [len(tokens) for tokens in sql_tokens]
    mean_sql_length = sum(sql_lengths) / len(sql_lengths)
    
    # Vocabulary size (unique tokens)
    nl_vocab = set()
    for tokens in nl_tokens:
        nl_vocab.update(tokens)
    
    sql_vocab = set()
    for tokens in sql_tokens:
        sql_vocab.update(tokens)
    
    return {
        'num_examples': num_examples,
        'mean_nl_length': mean_nl_length,
        'mean_sql_length': mean_sql_length,
        'nl_vocab_size': len(nl_vocab),
        'sql_vocab_size': len(sql_vocab),
        'tokenizer_vocab_size': len(tokenizer)
    }

def calculate_and_print_stats(label, nl_queries, sql_queries, tokenizer):
    """Calculate and print statistics"""
    print(f"\n{label}:")
    print("-" * 60)
    
    stats = get_stats(label, nl_queries, sql_queries, tokenizer)
    
    print(f"Number of examples: {stats['num_examples']}")
    print(f"Mean sentence length (NL): {stats['mean_nl_length']:.2f} tokens")
    print(f"Mean SQL query length: {stats['mean_sql_length']:.2f} tokens")
    print(f"Vocabulary size (natural language): {stats['nl_vocab_size']} unique tokens")
    print(f"Vocabulary size (SQL): {stats['sql_vocab_size']} unique tokens")
    print(f"Tokenizer vocabulary size: {stats['tokenizer_vocab_size']} tokens")

if __name__ == "__main__":
    calculate_statistics_after_preprocessing()
