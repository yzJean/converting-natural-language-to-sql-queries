import os
import re


def read_schema(schema_path):
    '''
    Read the .schema file and return it as a formatted string for prompts.

    Args:
        schema_path (str): Path to the schema file

    Returns:
        str: Formatted schema description
    '''
    with open(schema_path, 'r') as f:
        schema_content = f.read()

    # Return a simplified version or the full schema
    # For better prompting, we can format it nicely
    return f"Database Schema:\n{schema_content}\n"

def extract_sql_query(response):
    '''
    Extract the SQL query from the model's response.

    The Gemma model may format its response in various ways:
    - Could be wrapped in ```sql ... ``` code blocks
    - Could be plain text
    - Could have explanations before/after the query

    Args:
        response (str): The full response from the model

    Returns:
        str: The extracted SQL query
    '''
    # Try to extract from SQL code block first
    sql_block_pattern = r'```sql\s*(.*?)\s*```'
    match = re.search(sql_block_pattern, response, re.DOTALL | re.IGNORECASE)
    if match:
        sql = match.group(1).strip()
        return _validate_and_clean_sql(sql)

    # Try generic code block
    code_block_pattern = r'```\s*(.*?)\s*```'
    match = re.search(code_block_pattern, response, re.DOTALL)
    if match:
        sql = match.group(1).strip()
        return _validate_and_clean_sql(sql)

    # Look for SELECT statements - extract entire query
    # Gemma typically outputs SQL directly after "SQL:" prompt
    # Match SELECT and capture everything that looks like SQL
    select_pattern = r'(SELECT\s+.+?)(?:\n\s*\n|$)'
    match = re.search(select_pattern, response, re.DOTALL | re.IGNORECASE)
    if match:
        sql = match.group(1).strip()
        return _validate_and_clean_sql(sql)

    # If nothing else works, try to find anything that looks like SQL
    # Look for lines containing SQL keywords
    lines = response.split('\n')
    for line in lines:
        line_upper = line.upper().strip()
        if line_upper.startswith('SELECT'):
            # Found SELECT, extract until we hit proper termination
            sql_lines = [line]
            idx = lines.index(line)
            for next_line in lines[idx + 1:]:
                stripped = next_line.strip()
                # Stop if we hit an empty line followed by text or obvious non-SQL
                if not stripped or (stripped and not _looks_like_sql(stripped)):
                    break
                sql_lines.append(next_line)
            sql = ' '.join(sql_lines).strip()
            return _validate_and_clean_sql(sql)

    # Last resort: return the entire response cleaned up
    # Remove common model artifacts
    cleaned = response.strip()
    # Remove model start/end tokens if present
    cleaned = re.sub(r'<start_of_turn>.*?<end_of_turn>', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'<bos>|<eos>', '', cleaned)
    cleaned = cleaned.strip()

    return _validate_and_clean_sql(cleaned)


def _looks_like_sql(text):
    '''Helper function to check if a line looks like part of a SQL query'''
    sql_keywords = ['FROM', 'WHERE', 'AND', 'OR', 'JOIN', 'ON', 'GROUP', 'ORDER', 'HAVING', 'LIMIT', 'DISTINCT', 'AS', 'IN', 'BETWEEN', ')', '(']
    text_upper = text.upper()
    return any(keyword in text_upper for keyword in sql_keywords) or text.strip().endswith((',', '(', ')'))


def _validate_and_clean_sql(sql):
    '''
    Validate and clean SQL query to ensure it's complete.

    Args:
        sql (str): Raw SQL query

    Returns:
        str: Cleaned and validated SQL query
    '''
    sql = sql.strip()

    # Ensure the SQL query is in a single line
    sql = ' '.join(sql.splitlines())

    # Remove excessive spaces around parentheses and operators
    sql = re.sub(r'\s*([(),=<>])\s*', r'\1', sql)  # Remove spaces around (, ), =, <, >
    sql = re.sub(r'\s+', ' ', sql)  # Replace multiple spaces with a single space

    # Remove `%` symbols unless part of a valid LIKE clause
    sql = re.sub(r'(?<!LIKE )%+', '', sql)

    # Remove trailing semicolons (not needed for sqlite3.execute)
    if sql.endswith(';'):
        sql = sql[:-1].strip()

    # Check for incomplete queries - common patterns:
    # 1. Query ending with comparison operators without values
    incomplete_patterns = [
        r'\s+(=|<|>|<=|>=|!=|<>)\s*$',  # Ends with comparison operator
        r'\s+AND\s*$',  # Ends with AND
        r'\s+OR\s*$',   # Ends with OR
        r'\s+WHERE\s*$',  # Ends with WHERE
        r'\s+FROM\s*$',  # Ends with FROM
        r'\s+JOIN\s*$',  # Ends with JOIN
        r'\s+ON\s*$',    # Ends with ON
        r'\s+IN\s*\(\s*$',  # Ends with IN (
        r'\s+BETWEEN\s+[^A]*$',  # BETWEEN without AND
    ]

    for pattern in incomplete_patterns:
        if re.search(pattern, sql, re.IGNORECASE):
            # Query appears incomplete
            # Instead of returning empty, return a placeholder that's more informative
            print(f"Warning: Detected incomplete SQL query: {sql[:100]}...")
            return "?"  # Explicit marker for incomplete queries

    # Check parentheses are balanced
    if sql.count('(') != sql.count(')'):
        # Try to balance by adding missing closing parentheses
        missing = sql.count('(') - sql.count(')')
        if missing > 0:
            sql += ')' * missing

    return sql

def save_logs(output_path, sql_em, record_em, record_f1, error_msgs):
    '''
    Save the logs of the experiment to files.
    You can change the format as needed.
    '''
    with open(output_path, "w") as f:
        f.write(f"SQL EM: {sql_em}\nRecord EM: {record_em}\nRecord F1: {record_f1}\n")
        f.write(f"\n=== Error Messages ===\n")
        for i, msg in enumerate(error_msgs):
            if msg:  # Only write non-empty error messages
                f.write(f"Query {i}: {msg}\n")


def save_prompts(prompts, output_path):
    '''
    Save all prompts sent to the model to a text file.
    Each prompt is separated by a delimiter for easy reading.

    Args:
        prompts (List[str]): List of prompts sent to the model
        output_path (str): Path to save the prompts file
    '''
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for i, prompt in enumerate(prompts):
            # Write a delimiter and index for each prompt
            f.write(f"{'='*80}\n")
            f.write(f"PROMPT {i+1}/{len(prompts)}\n")
            f.write(f"{'='*80}\n")
            f.write(prompt)
            f.write("\n\n")

        # Write summary at the end
        f.write(f"{'='*80}\n")
        f.write(f"SUMMARY: {len(prompts)} prompts saved\n")
        f.write(f"{'='*80}\n")