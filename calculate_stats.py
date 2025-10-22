"""
Script to calculate data statistics before any pre-processing for the assignment report.
This follows the current implementation in train_t5.py and load_data.py.
"""

import os
from transformers import T5TokenizerFast

def load_lines(path):
    """Load lines from a file"""
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def calculate_statistics():
    """Calculate statistics before any pre-processing"""
    
    # Initialize T5 tokenizer (as specified in the assignment)
    tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
    
    data_folder = 'data'
    
    # Load training data
    train_nl = load_lines(os.path.join(data_folder, 'train.nl'))
    train_sql = load_lines(os.path.join(data_folder, 'train.sql'))
    
    # Load dev data
    dev_nl = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_sql = load_lines(os.path.join(data_folder, 'dev.sql'))
    
    # Calculate statistics for training set
    print("="*70)
    print("TRAINING SET STATISTICS (Before Pre-processing)")
    print("="*70)
    
    # Number of examples
    train_num_examples = len(train_nl)
    print(f"Number of examples: {train_num_examples}")
    
    # Tokenize all natural language queries
    train_nl_tokens = [tokenizer.encode(nl, add_special_tokens=False) for nl in train_nl]
    train_nl_lengths = [len(tokens) for tokens in train_nl_tokens]
    train_mean_nl_length = sum(train_nl_lengths) / len(train_nl_lengths)
    print(f"Mean sentence length (NL): {train_mean_nl_length:.2f} tokens")
    
    # Tokenize all SQL queries
    train_sql_tokens = [tokenizer.encode(sql, add_special_tokens=False) for sql in train_sql]
    train_sql_lengths = [len(tokens) for tokens in train_sql_tokens]
    train_mean_sql_length = sum(train_sql_lengths) / len(train_sql_lengths)
    print(f"Mean SQL query length: {train_mean_sql_length:.2f} tokens")
    
    # Vocabulary size (unique tokens)
    train_nl_vocab = set()
    for tokens in train_nl_tokens:
        train_nl_vocab.update(tokens)
    print(f"Vocabulary size (natural language): {len(train_nl_vocab)} unique tokens")
    
    train_sql_vocab = set()
    for tokens in train_sql_tokens:
        train_sql_vocab.update(tokens)
    print(f"Vocabulary size (SQL): {len(train_sql_vocab)} unique tokens")
    
    # Calculate statistics for dev set
    print("\n" + "="*70)
    print("DEV SET STATISTICS (Before Pre-processing)")
    print("="*70)
    
    # Number of examples
    dev_num_examples = len(dev_nl)
    print(f"Number of examples: {dev_num_examples}")
    
    # Tokenize all natural language queries
    dev_nl_tokens = [tokenizer.encode(nl, add_special_tokens=False) for nl in dev_nl]
    dev_nl_lengths = [len(tokens) for tokens in dev_nl_tokens]
    dev_mean_nl_length = sum(dev_nl_lengths) / len(dev_nl_lengths)
    print(f"Mean sentence length (NL): {dev_mean_nl_length:.2f} tokens")
    
    # Tokenize all SQL queries
    dev_sql_tokens = [tokenizer.encode(sql, add_special_tokens=False) for sql in dev_sql]
    dev_sql_lengths = [len(tokens) for tokens in dev_sql_tokens]
    dev_mean_sql_length = sum(dev_sql_lengths) / len(dev_sql_lengths)
    print(f"Mean SQL query length: {dev_mean_sql_length:.2f} tokens")
    
    # Vocabulary size (unique tokens)
    dev_nl_vocab = set()
    for tokens in dev_nl_tokens:
        dev_nl_vocab.update(tokens)
    print(f"Vocabulary size (natural language): {len(dev_nl_vocab)} unique tokens")
    
    dev_sql_vocab = set()
    for tokens in dev_sql_tokens:
        dev_sql_vocab.update(tokens)
    print(f"Vocabulary size (SQL): {len(dev_sql_vocab)} unique tokens")
    
    # Print LaTeX table format
    print("\n" + "="*70)
    print("LATEX TABLE FORMAT")
    print("="*70)
    print("\\begin{table}[h!]")
    print("\\centering")
    print("\\begin{tabular}{lcc}")
    print("\\toprule")
    print("Statistics Name & Train & Dev \\\\")
    print("\\midrule")
    print(f"Number of examples & {train_num_examples} & {dev_num_examples} \\\\")
    print(f"Mean sentence length & {train_mean_nl_length:.2f}& {dev_mean_nl_length:.2f} \\\\")
    print(f"Mean SQL query length & {train_mean_sql_length:.2f}& {dev_mean_sql_length:.2f}  \\\\")
    print(f"Vocabulary size (natural language)& {len(train_nl_vocab)}& {len(dev_nl_vocab)}  \\\\")
    print(f"Vocabulary size (SQL)& {len(train_sql_vocab)}& {len(dev_sql_vocab)}  \\\\")
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\caption{Data statistics before any pre-processing.}")
    print("\\label{tab:data_stats_before}")
    print("\\end{table}")

if __name__ == "__main__":
    calculate_statistics()
