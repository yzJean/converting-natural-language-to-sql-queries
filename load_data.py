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

PAD_IDX = 0

class T5Dataset(Dataset):
    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        self.split = split
        self.data_folder = data_folder
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')

        # Process the data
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

    def __len__(self): # This allows PyTorch's DataLoader to know how many iterations are needed to process the entire dataset.
        # It should return the number of examples in the dataset split
        return len(self.nl_queries)

    # Acts as an interface between your raw data and the PyTorch DataLoader, allowing the DataLoader to efficiently fetch and batch individual samples during training or evaluation. The DataLoader will call this method internally with different idx values to construct mini-batches for your model.
    def __getitem__(self, idx):
        # loads and returns a sample from the dataset at the given index idx.
        nl_query = self.nl_queries[idx]

        # Optional: Add task prefix to help T5 understand the task better
        # Uncomment the line below if you want to use task prefix
        # nl_query = "translate to SQL: " + nl_query

        # Tokenize the natural language input
        # behaves just like a standard python dictionary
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
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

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

    # For T5 teacher forcing:
    # - decoder_inputs: prepend pad token (decoder start token), remove last token
    # - decoder_targets: the original tokens (what we want to predict)

    batch_size = decoder_padded.shape[0]
    # Create decoder inputs by prepending pad token (T5's decoder start token)
    decoder_start_tokens = torch.zeros((batch_size, 1), dtype=torch.long)  # Pad token as start
    decoder_inputs = torch.cat([decoder_start_tokens, decoder_padded[:, :-1]], dim=1)

    # Targets are the original tokens (shifted by the prepended start token)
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

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    print("Loading T5 data: training...")
    train_loader = get_dataloader(batch_size, "train")
    print("Loading T5 data: dev...")
    dev_loader = get_dataloader(test_batch_size, "dev")
    print("Loading T5 data: test...")
    test_loader = get_dataloader(test_batch_size, "test")
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines() # read all lines into a list
        lines = [line.strip() for line in lines] # strip whitespace/newline characters from each line
    return lines

def load_prompting_data(data_folder):
    # TODO - This is for Part 3 (prompting), not needed for Parts 1 & 2
    train_x = []
    train_y = []
    dev_x = []
    dev_y = []
    test_x = []
    return train_x, train_y, dev_x, dev_y, test_x