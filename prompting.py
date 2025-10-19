import os, argparse, random
from tqdm import tqdm

import torch
from transformers import GemmaTokenizerFast, GemmaForCausalLM
from transformers import GemmaTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig

from utils import set_random_seeds, compute_metrics, save_queries_and_records, compute_records
from prompting_utils import read_schema, extract_sql_query, save_logs, save_prompts
from load_data import load_prompting_data

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

# Global variables
TRAIN_X, TRAIN_Y, SCHEMA_TEXT = None, None, None

MAX_NEW_TOKENS = 1024

########## TASK 3: PROMPTING ##########
def get_args():
    '''
    Arguments for prompting. You may choose to change or extend these as you see fit.
    '''
    parser = argparse.ArgumentParser(
        description='Text-to-SQL experiments with prompting.')

    parser.add_argument('-s', '--shot', type=int, default=0,
                        help='Number of examples for k-shot learning (0 for zero-shot)')
    parser.add_argument('-m', '--model', type=str, default='gemma',
                        help='Model to use for prompting: gemma (gemma-1.1-2b-it) or codegemma (codegemma-7b-it)')
    parser.add_argument('-q', '--quantization', action='store_true',
                        help='Use a quantized version of the model (e.g. 4bits)')
    parser.add_argument('--selection_strategy', type=str, default='keyword',
                        choices=['random', 'first', 'keyword', 'hybrid'],
                        help='Strategy for selecting k-shot examples: random, first, keyword, or hybrid (best)')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed to help reproducibility')
    parser.add_argument('--experiment_name', type=str, default='experiment',
                        help="How should we name this experiment?")
    args = parser.parse_args()
    return args


def create_prompt(sentence, k, selection_strategy='keyword'):
    '''
    Function for creating a prompt for zero or few-shot prompting.

    Args:
        * sentence (str): A text string (natural language query to convert to SQL)
        * k (int): Number of examples in k-shot prompting
        * selection_strategy (str): Strategy for selecting k-shot examples:
            - 'random': Random selection (seeded for reproducibility)
            - 'first': First k examples from training set
            - 'keyword': Select based on natural language keyword similarity
            - 'hybrid': Best approach - combines multiple similarity metrics
    Returns:
        * prompt (str): The formatted prompt to send to the model
    '''
    global TRAIN_X, TRAIN_Y, SCHEMA_TEXT

    # Use simplified schema to reduce prompt length and memory usage
    db_schema = """DATABASE SCHEMA:

Entities and Key Relationships:
city(city_code, city_name, state_code, country_name, time_zone_code)
→ A city can have one or more airports (airport_service.city_code).

airport(airport_code, airport_name)
→ Linked to airport_service.

airport_service(airport_code, city_code)
→ Connects airports and cities.
→ Used to find flight origins and destinations.

flight(flight_id, from_airport, to_airport, airline_code, flight_days, departure_time, arrival_time, connections, stops, aircraft_code_sequence)
→ Connects airports.
→ Related to cities through airport_service.

days(days_code, day_name)
→ Decodes flight.flight_days.

date_day(year, month_number, day_number, day_name)
→ Represents a calendar date; join via day_name.

flight_fare(flight_id, fare_id)
→ Bridge table linking flights and fares.

fare(fare_id, from_airport, to_airport, fare_basis_code, fare_airline, one_direction_cost, round_trip_cost, round_trip_required, restriction_code)
→ Represents ticket pricing between airports.

fare_basis(fare_basis_code, booking_class, class_type, premium, economy, discounted, night, season, basis_days)
→ Describes the fare code type.

aircraft(aircraft_code, aircraft_description, manufacturer, basic_type, capacity, propulsion, wide_body, engines)
→ Describes aircraft used by flights.

state(state_code, state_name, country_name)
→ Describes administrative regions.

flight_stop(flight_id, stop_number, stop_airport, arrival_time, departure_time, stop_days)
→ Intermediate stops on multi-leg flights.
"""

    instruction = f""" You are an expert text-to-SQL translator for a flight information database. Your goal is to convert a natural language query into a valid SQL query using the schema below.

{db_schema}

MANDATORY RULES (Strictly Enforced):
1. NO MARKDOWN — never use ```sql or code blocks.
2. ONLY OUTPUT THE SQL QUERY.
3. Use implicit joins (FROM ... , ... WHERE) — no JOIN ... ON.
4. Use SELECT DISTINCT for all queries unless explicitly counting.
5. Time values are integers (e.g., BETWEEN 800 AND 1200, not '08:00').
6. City names only exist in city.city_name.
7. To connect flights and cities: flight.from_airport = airport_service_1.airport_code AND airport_service_1.city_code = city_1.city_code AND city_1.city_name = '<FROM_CITY>' flight.to_airport = airport_service_2.airport_code AND airport_service_2.city_code = city_2.city_code AND city_2.city_name = '<TO_CITY>'
8. To link flight with date/day: flight.flight_days = days_1.days_code AND days_1.day_name = date_day_1.day_name
9. To link fares: flight.flight_id = flight_fare_1.flight_id AND flight_fare_1.fare_id = fare_1.fare_id
10. Always declare all tables used (e.g., include date_day date_day_1 if referencing it).
11. No invalid fields (e.g., no airport.city_name, flight.fare_id, or fare_basis without join).
12. Alias all repeated tables with suffixes (_1, _2, etc.).

OUTPUT: Only the SQL query. No explanations.
"""
    # Build the prompt
    prompt_parts = [instruction]

    # Add few-shot examples if k > 0
    if k > 0:
        prompt_parts.append("Study the examples below.\nExamples:\n")

        # Select k examples from training data using specified strategy
        if selection_strategy == 'random':
            # Random selection (seeded for reproducibility)
            example_indices = random.sample(range(len(TRAIN_X)), min(k, len(TRAIN_X)))

        elif selection_strategy == 'first':
            # First k examples
            example_indices = list(range(min(k, len(TRAIN_X))))

        elif selection_strategy == 'keyword':
            # Use keyword-based similarity
            from sql_similarity import SQLSimilarityMatcher
            matcher = SQLSimilarityMatcher(TRAIN_X, TRAIN_Y)
            example_indices = matcher.select_by_nl_keywords(sentence, k)

        elif selection_strategy == 'hybrid':
            # Best approach: hybrid similarity (recommended!)
            # This combines complexity, table overlap, pattern matching, and keyword similarity
            from sql_similarity import SQLSimilarityMatcher
            matcher = SQLSimilarityMatcher(TRAIN_X, TRAIN_Y)
            # Use hybrid selection which combines all similarity strategies
            # Since we don't have the true SQL for the test query, pass None
            example_indices = matcher.select_hybrid(sentence, None, k)

        else:
            # Default to random if unknown strategy
            print(f"Warning: Unknown selection strategy '{selection_strategy}', using 'random'")
            example_indices = random.sample(range(len(TRAIN_X)), min(k, len(TRAIN_X)))

        for i, idx in enumerate(example_indices, 1):
            nl_query = TRAIN_X[idx]
            sql_query = TRAIN_Y[idx]
            prompt_parts.append(f"Example {i}:")
            prompt_parts.append(f"Question: {nl_query}")
            prompt_parts.append(f"SQL: {sql_query}\n")

    # Add the current query
    prompt_parts.append("\nNow convert this query:")
    prompt_parts.append(f"Question: {sentence}")
    prompt_parts.append("SQL:")

    return "\n".join(prompt_parts)


def exp_kshot(tokenizer, model, inputs, k, prompt_path=None, selection_strategy='keyword'):
    '''
    k-shot prompting experiments using the provided model and tokenizer. 
    This function generates SQL queries from text prompts and evaluates their accuracy.

    Args:
        * tokenizer: The tokenizer for the model
        * model: The language model
        * inputs (List[str]): A list of text strings (natural language queries)
        * k (int): Number of examples in k-shot prompting
        * prompt_path (str, optional): Path to save all prompts (one per line)
        * selection_strategy (str): Strategy for selecting k-shot examples ('random', 'first', 'keyword', 'hybrid')
    Returns:
        * prompts (List[str]): All prompts sent to the model
        * raw_outputs (List[str]): Raw model responses (generated SQL only)
        * extracted_queries (List[str]): Extracted SQL queries
    '''
    prompts = []
    raw_outputs = []
    extracted_queries = []

    for i, sentence in tqdm(enumerate(inputs), total=len(inputs), desc=f"{k}-shot prompting"):
        prompt = create_prompt(sentence, k, selection_strategy)
        prompts.append(prompt)

        input_ids = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = model.generate(
                **input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        # IMPORTANT: Only decode the newly generated tokens, not the entire sequence
        # outputs[0] contains [input_tokens + generated_tokens]
        # We want to skip the input prompt and only get the generated SQL
        prompt_length = input_ids['input_ids'].shape[1]
        generated_tokens = outputs[0][prompt_length:]  # Skip the prompt tokens
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        raw_outputs.append(response)

        # Extract the SQL query from the response
        extracted_query = extract_sql_query(response)
        extracted_queries.append(extracted_query)

        # Clear GPU cache periodically to prevent memory buildup
        if (i + 1) % 10 == 0:  # Clear every 10 iterations
            torch.cuda.empty_cache()

    # Final cache clear
    torch.cuda.empty_cache()

    # Save prompts to file if path provided
    if prompt_path:
        save_prompts(prompts, prompt_path)
        print(f"  Prompts saved to {prompt_path}")

    return raw_outputs, extracted_queries


def eval_outputs(eval_x, eval_y, gt_sql_path, model_sql_path, gt_record_path, model_record_path, extracted_queries):
    '''
    Evaluate the outputs of the model by computing the metrics.

    Args:
        * eval_x (List[str]): Natural language queries
        * eval_y (List[str]): Ground truth SQL queries (can be None for test set)
        * gt_sql_path (str): Path to ground truth SQL file
        * model_sql_path (str): Path to save model-generated SQL queries
        * gt_record_path (str): Path to ground truth records
        * model_record_path (str): Path to save model-generated records
        * extracted_queries (List[str]): Model-generated SQL queries

    Returns:
        * sql_em (float): SQL exact match score
        * record_em (float): Record exact match score
        * record_f1 (float): Record F1 score
        * model_error_msgs (List[str]): Error messages from executing queries
        * error_rate (float): Proportion of queries that caused errors
    '''
    # Save the queries and compute records
    save_queries_and_records(extracted_queries, model_sql_path, model_record_path)

    # Compute metrics
    sql_em, record_em, record_f1, model_error_msgs = compute_metrics(
        gt_sql_path,
        model_sql_path,
        gt_record_path,
        model_record_path
    )

    # Compute error rate
    error_count = sum(1 for msg in model_error_msgs if msg)
    error_rate = error_count / len(model_error_msgs) if len(model_error_msgs) > 0 else 0.0

    return sql_em, record_em, record_f1, model_error_msgs, error_rate


def initialize_model_and_tokenizer(model_name, to_quantize=False):
    '''
    Args:
        * model_name (str): Model name ("gemma" or "codegemma").
        * to_quantize (bool): Use a quantized version of the model (e.g. 4bits)
    
    To access to the model on HuggingFace, you need to log in and review the 
    conditions and access the model's content.
    '''
    if model_name == "gemma":
        model_id = "google/gemma-1.1-2b-it"
        tokenizer = GemmaTokenizerFast.from_pretrained(model_id)
        # Load with memory optimizations
        model = GemmaForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",  # Automatically handle device placement
            low_cpu_mem_usage=True,
        )
    elif model_name == "codegemma":
        model_id = "google/codegemma-7b-it"
        tokenizer = GemmaTokenizer.from_pretrained(model_id)
        if to_quantize:
            nf4_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=nf4_config,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                low_cpu_mem_usage=True,
            )

    return tokenizer, model


def main():
    '''
    Main function for running prompting experiments.
    This pipeline loads data, initializes the model, runs k-shot experiments,
    and evaluates the results.
    '''
    # RuntimeError: cutlassF: no kernel found to launch!
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)

    global TRAIN_X, TRAIN_Y, SCHEMA_TEXT

    args = get_args()
    shot = args.shot
    model_name = args.model
    to_quantize = args.quantization
    experiment_name = args.experiment_name
    selection_strategy = args.selection_strategy

    set_random_seeds(args.seed)

    # Load data
    data_folder = 'data/'
    TRAIN_X, TRAIN_Y, dev_x, dev_y, test_x = load_prompting_data(data_folder)

    # Load database schema for prompts
    schema_path = 'data/flight_database.schema'
    SCHEMA_TEXT = read_schema(schema_path)

    print(f"Loaded {len(TRAIN_X)} training examples")
    print(f"Loaded {len(dev_x)} dev examples")
    print(f"Loaded {len(test_x)} test examples")

    # Model and tokenizer
    print(f"Initializing {model_name} model...")
    tokenizer, model = initialize_model_and_tokenizer(model_name, to_quantize)
    print("Model initialized successfully!")

    # Run experiments on dev and test sets
    # for eval_split in ["dev", "test"]:
    for eval_split in ["dev"]:
        print(f"\n{'='*60}")
        print(f"Running {shot}-shot experiment on {eval_split} set)")
        print(f"{'='*60}")

        eval_x, eval_y = (dev_x, dev_y) if eval_split == "dev" else (test_x, None)

        # Define paths for saving results
        model_sql_path = os.path.join(f'results/gemma_{experiment_name}_{eval_split}.sql')
        model_record_path = os.path.join(f'records/gemma_{experiment_name}_{eval_split}.pkl')
        prompt_path = os.path.join(f'prompts/gemma_{experiment_name}_{eval_split}_prompts.txt')

        # Generate SQL queries and save prompts
        raw_outputs, extracted_queries = exp_kshot(tokenizer, model, eval_x, shot, prompt_path, selection_strategy)
        print(f"\nGenerated {len(extracted_queries)} SQL queries on {eval_split} set")

        # For evaluation, we need ground truth paths
        if eval_split == "dev":
            gt_sql_path = os.path.join(f'data/{eval_split}.sql')
            gt_record_path = os.path.join(f'records/ground_truth_{eval_split}.pkl')

            # Evaluate
            sql_em, record_em, record_f1, model_error_msgs, error_rate = eval_outputs(
                eval_x, eval_y,
                gt_sql_path=gt_sql_path,
                model_sql_path=model_sql_path,
                gt_record_path=gt_record_path,
                model_record_path=model_record_path,
                extracted_queries=extracted_queries
            )

            print(f"\n{eval_split} set results:")
            print(f"  SQL EM: {sql_em:.4f}")
            print(f"  Record EM: {record_em:.4f}")
            print(f"  Record F1: {record_f1:.4f}")
            print(f"  Error rate: {error_rate*100:.2f}% of queries had SQL errors")

            log_path = f"results/gemma_{experiment_name}_{eval_split}_log.txt"
            save_logs(log_path, sql_em, record_em, record_f1, model_error_msgs)
            print(f"  Logs saved to {log_path}")
        else:
            # For test set, just save the queries and records
            save_queries_and_records(extracted_queries, model_sql_path, model_record_path)
        print(f"Results saved:")
        print(f"  SQL queries: {model_sql_path}")
        print(f"  Records: {model_record_path}")
        print(f"  Prompts: {prompt_path}")

    print(f"\n{'='*60}")
    print("Experiment completed!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()