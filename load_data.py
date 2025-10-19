import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')

# Based on Unigram.
# https://huggingface.co/docs/transformers/main/en/model_doc/t5#transformers.T5TokenizerFast
from transformers import T5TokenizerFast

import torch

# Import augmentation utilities
from data_augmentation import SQLDataAugmenter, create_curriculum_stages

PAD_IDX = 0

class T5Dataset(Dataset):
    def __init__(self, data_folder, split, nl_queries=None, sql_queries=None):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.

        Args:
            data_folder: Path to data folder
            split: 'train', 'dev', or 'test'
            nl_queries: Optional pre-loaded natural language queries (for curriculum/augmentation)
            sql_queries: Optional pre-loaded SQL queries (for curriculum/augmentation)
        '''
        self.split = split
        self.data_folder = data_folder
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')

        # Add SQL comparison operators as special tokens (NOT keywords!)
        # Keywords like SELECT, FROM, WHERE, AND, OR, IN, ON cause problems
        # because they match as substrings in regular words:
        #   - "airport" contains "OR" -> would split incorrectly
        #   - "DISTINCT" contains "IN" -> would split incorrectly
        #   - "from_airport" contains "FROM" -> would split incorrectly
        # But comparison operators are safe to add because they won't appear
        # as substrings in regular text. We add them with surrounding spaces
        # to match how they appear in SQL: "time > 800" not "time>800"
        sql_operators = [
            '_<',   # Less than (with spaces)
            '_>',   # Greater than (with spaces)
            '_<=',  # Less than or equal
            '_>=',  # Greater than or equal
            '_=',   # Equals (with spaces to distinguish from table=alias)
            '_!=',  # Not equals
            '_<>',  # Alternative not equals
        ]

        # Check which tokens are not already in vocabulary
        new_tokens = [token for token in sql_operators if token not in self.tokenizer.get_vocab()]

        if new_tokens:
            num_added = self.tokenizer.add_tokens(new_tokens)
            print(f"Added {num_added} SQL comparison operator tokens to vocabulary")
            print(f"  New vocab size: {len(self.tokenizer)}")
        else:
            print("All SQL operators already in vocabulary")

        # Process the data - use provided queries if available (for curriculum/augmentation)
        if nl_queries is not None and sql_queries is not None:
            self.nl_queries = nl_queries
            self.sql_queries = sql_queries
        else:
            self.nl_queries, self.sql_queries = self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        # Load natural language queries
        nl_path = os.path.join(data_folder, f'{split}.nl')
        nl_queries = load_lines(nl_path)

        # Load SQL queries (not available for test set)
        sql_queries = None
        if split != 'test':
            sql_path = os.path.join(data_folder, f'{split}.sql')
            sql_queries = load_lines(sql_path)

        return nl_queries, sql_queries

    # This allows PyTorch's DataLoader to know how many iterations are needed to process the entire dataset.
    def __len__(self):
        return len(self.nl_queries)

    # Acts as an interface between your raw data and the PyTorch DataLoader, allowing the DataLoader to efficiently fetch and batch individual samples during training or evaluation. The DataLoader will call this method internally with different idx values to construct mini-batches for your model.
    def __getitem__(self, idx):
        nl_query = self.nl_queries[idx]

        '''
            tokenize() 將文字分解成 subword tokens，每個 token 是 vocabulary 中的一個獨立條目，"airport" 可能被分解成 ['▁air', 'port'] 兩個 tokens，或者如果 "airport" 整個詞在 vocab 中，就是 ['▁airport'] 一個 token
            例如：nl_query = "list all flights from boston"
            # 內部過程（你看不到，但 tokenizer 在做）
            tokens = ['▁list', '▁all', '▁flight', 's', '▁from', '▁boston']
            # 查找每個 token 在 vocabulary 中的 ID
            vocabulary = {
                '<pad>': 0,
                '</s>': 1,
                '▁list': 1234,
                '▁all': 234,
                '▁flight': 567,
                's': 89,
                '▁from': 890,
                '▁boston': 456,
                ...
            }
            # 轉換結果
            token_ids = [1234, 234, 567, 89, 890, 456]
            encoder_inputs = {
                'input_ids': tensor([[1234, 234, 567, 89, 890, 456]]),  # ← Token IDs
                'attention_mask': tensor([[1, 1, 1, 1, 1, 1]])          # ← 注意力遮罩
            }
        '''
        encoder_inputs = self.tokenizer(
            nl_query, # single string: "list all flights from boston"
            return_tensors='pt', # return tensors as PyTorch tensors
            add_special_tokens=True
        )
        # Check the type
        # print(type(encoder_inputs))
        # # Output: <class 'transformers.tokenization_utils_base.BatchEncoding'>
        # Check what's inside
        # print(encoder_inputs)
        # # Output: {'input_ids': tensor([[...]]), 'attention_mask': tensor([[...]])}
        # Check the shape
        # print(encoder_inputs['input_ids'].shape)
        # # Output: torch.Size([1, 7])  # [batch_size, sequence_length]

        encoder_input_ids = encoder_inputs['input_ids'].squeeze(0)
        encoder_attention_mask = encoder_inputs['attention_mask'].squeeze(0)

        if self.split != 'test':
            sql_query = self.sql_queries[idx]

            # Tokenize the SQL output
            decoder_inputs = self.tokenizer(
                sql_query,
                return_tensors='pt',
                add_special_tokens=True
            )
            decoder_input_ids = decoder_inputs['input_ids'].squeeze(0)

            return encoder_input_ids, encoder_attention_mask, decoder_input_ids
        else:
            return encoder_input_ids, encoder_attention_mask

# Collate function for training and validation
def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_input_ids = [item[0] for item in batch]
    encoder_attention_masks = [item[1] for item in batch]
    decoder_input_ids = [item[2] for item in batch]

    # Pad encoder inputs
    encoder_ids = pad_sequence(encoder_input_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = pad_sequence(encoder_attention_masks, batch_first=True, padding_value=0)

    # Pad decoder inputs (these are the target SQL tokens)
    decoder_padded = pad_sequence(decoder_input_ids, batch_first=True, padding_value=PAD_IDX)


    '''
    For T5 teacher forcing:
    decoder_inputs: [<pad>, tok1, tok2, ...]  ← Input to decoder
    decoder_targets: [tok1, tok2, tok3, ...]  ← Target to predict
    Example: batch_size = 3

    # 3 padded samples in each batch (assume PAD_IDX = 0):
    decoder_padded = tensor([
        [SELECT, FROM, flights, <pad>],  # sample 1
        [SELECT, WHERE, city, =],        # sample 2
        [INSERT, INTO, table, <pad>]     # sample 3
    ])  # Shape: (3, 4)

    # Start tokens - each sample need a its own start token:
    decoder_start_tokens = tensor([
        [0],  # sample 1 的 start token
        [0],  # sample 2 的 start token
        [0]   # sample 3 的 start token
    ])  # Shape: (3, 1)

    # After concatnating(teacher forcing input):
    decoder_inputs = torch.cat([decoder_start_tokens, decoder_padded[:, :-1]], dim=1)
    # results
    # tensor([
    #     [0, SELECT, FROM, flights],    # sample 1
    #     [0, SELECT, WHERE, city],      # sample 2
    #     [0, INSERT, INTO, table]       # sample 3
    # ])  # Shape: (3, 4)
    '''
    batch_size = decoder_padded.shape[0]
    decoder_start_tokens = torch.zeros((batch_size, 1), dtype=torch.long)
    decoder_inputs = torch.cat([decoder_start_tokens, decoder_padded[:, :-1]], dim=1)

    # Targets are the original tokens
    decoder_targets = decoder_padded

    # Initial decoder input is just the start token (for generation)
    initial_decoder_inputs = decoder_start_tokens

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs

# Collate function for test set
def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_input_ids = [item[0] for item in batch]
    encoder_attention_masks = [item[1] for item in batch]

    # Pad encoder inputs
    encoder_ids = pad_sequence(encoder_input_ids, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = pad_sequence(encoder_attention_masks, batch_first=True, padding_value=0)

    # For test inference, we need to create initial decoder inputs
    # T5 uses pad token as the start token for generation
    batch_size = encoder_ids.shape[0]
    initial_decoder_inputs = torch.zeros((batch_size, 1), dtype=torch.long)

    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split, nl_queries=None, sql_queries=None):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split, nl_queries, sql_queries)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size, use_augmentation=False, augmentation_factor=2):
    """
    Load T5 data with optional augmentation

    Args:
        batch_size: Training batch size
        test_batch_size: Test/dev batch size
        use_augmentation: Whether to augment training data
        augmentation_factor: How many augmented versions per example

    Returns:
        train_loader, dev_loader, test_loader, vocab_size
    """
    print("Loading T5 data: training...")

    # Load original training data
    data_folder = 'data'
    train_nl = load_lines(os.path.join(data_folder, 'train.nl'))
    train_sql = load_lines(os.path.join(data_folder, 'train.sql'))

    # Apply data augmentation if requested
    if use_augmentation:
        print(f"\n{'='*60}")
        print("APPLYING DATA AUGMENTATION")
        print(f"{'='*60}")
        augmenter = SQLDataAugmenter(seed=42)
        train_nl, train_sql = augmenter.augment_dataset(
            train_nl, train_sql,
            augmentation_factor=augmentation_factor
        )
        print(f"{'='*60}\n")

    train_loader = get_dataloader(batch_size, "train", train_nl, train_sql)

    print("Loading T5 data: dev...")
    dev_loader = get_dataloader(test_batch_size, "dev")
    print("Loading T5 data: test...")
    test_loader = get_dataloader(test_batch_size, "test")

    # Get the vocabulary size from the tokenizer (including any added SQL tokens)
    vocab_size = len(train_loader.dataset.tokenizer)
    print(f"Tokenizer vocabulary size: {vocab_size}")

    return train_loader, dev_loader, test_loader, vocab_size


def load_t5_data_curriculum(batch_size, test_batch_size, num_stages=4,
                           use_augmentation=False, augmentation_factor=2):
    """
    Load T5 data with curriculum learning stages

    Args:
        batch_size: Training batch size
        test_batch_size: Test/dev batch size
        num_stages: Number of curriculum stages
        use_augmentation: Whether to augment training data
        augmentation_factor: How many augmented versions per example

    Returns:
        stage_loaders: List of train_loaders for each curriculum stage
        dev_loader: Development set loader
        test_loader: Test set loader
        vocab_size: Vocabulary size
    """
    print("Loading T5 data with CURRICULUM LEARNING...")
    print(f"{'='*60}")

    # Load original training data
    data_folder = 'data'
    train_nl = load_lines(os.path.join(data_folder, 'train.nl'))
    train_sql = load_lines(os.path.join(data_folder, 'train.sql'))

    # Apply data augmentation if requested (BEFORE creating curriculum stages)
    if use_augmentation:
        print(f"\nAPPLYING DATA AUGMENTATION FIRST")
        print(f"{'='*60}")
        augmenter = SQLDataAugmenter(seed=42)
        train_nl, train_sql = augmenter.augment_dataset(
            train_nl, train_sql,
            augmentation_factor=augmentation_factor
        )
        print(f"{'='*60}\n")

    # Create curriculum stages
    print("CREATING CURRICULUM STAGES")
    print(f"{'='*60}")
    curriculum_stages = create_curriculum_stages(train_nl, train_sql, num_stages=num_stages)
    print(f"{'='*60}\n")

    # Create data loaders for each stage
    stage_loaders = []
    for stage_idx, (stage_nl, stage_sql) in enumerate(curriculum_stages):
        loader = get_dataloader(batch_size, "train", stage_nl, stage_sql)
        stage_loaders.append(loader)

    print("Loading T5 data: dev...")
    dev_loader = get_dataloader(test_batch_size, "dev")
    print("Loading T5 data: test...")
    test_loader = get_dataloader(test_batch_size, "test")

    # Get the vocabulary size
    vocab_size = len(stage_loaders[0].dataset.tokenizer)
    print(f"Tokenizer vocabulary size: {vocab_size}")

    return stage_loaders, dev_loader, test_loader, vocab_size


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines() # read all lines into a list
        lines = [line.strip() for line in lines] # strip whitespace/newline characters from each line
    return lines

def load_prompting_data(data_folder):
    '''
    Load data for prompting experiments.

    Args:
        data_folder (str): Path to the folder containing the data files

    Returns:
        train_x (List[str]): Natural language queries for training (for few-shot examples)
        train_y (List[str]): SQL queries for training (for few-shot examples)
        dev_x (List[str]): Natural language queries for development
        dev_y (List[str]): SQL queries for development (ground truth)
        test_x (List[str]): Natural language queries for test
    '''
    # Load training data (for few-shot examples)
    train_nl_path = os.path.join(data_folder, 'train.nl')
    train_sql_path = os.path.join(data_folder, 'train.sql')
    train_x = load_lines(train_nl_path)
    train_y = load_lines(train_sql_path)

    # Load development data
    dev_nl_path = os.path.join(data_folder, 'dev.nl')
    dev_sql_path = os.path.join(data_folder, 'dev.sql')
    dev_x = load_lines(dev_nl_path)
    dev_y = load_lines(dev_sql_path)

    # Load test data (no SQL ground truth for test)
    test_nl_path = os.path.join(data_folder, 'test.nl')
    test_x = load_lines(test_nl_path)

    return train_x, train_y, dev_x, dev_y, test_x