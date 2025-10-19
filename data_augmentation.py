"""
Data Augmentation Module for Text-to-SQL
Provides various augmentation techniques to expand training data
"""

import random
import re
from typing import List, Tuple
from copy import deepcopy


class SQLDataAugmenter:
    """
    Augments text-to-SQL training data using multiple strategies:
    1. Paraphrasing natural language queries
    2. Synonym replacement
    3. Entity substitution
    4. Query restructuring
    """
    
    def __init__(self, seed=42):
        random.seed(seed)
        
        # Define paraphrase templates for common patterns
        self.paraphrase_patterns = {
            # Show/Display/List patterns
            r'^show (me )?(.+)': [
                'display {}',
                'list {}',
                'get {}',
                'find {}',
                'give me {}',
                'i want to see {}',
                'what are {}',
            ],
            r'^list (.+)': [
                'show {}',
                'display {}',
                'get {}',
                'what are {}',
            ],
            r'^what (.+)': [
                'show {}',
                'list {}',
                'display {}',
                'tell me {}',
            ],
            r'^find (.+)': [
                'show {}',
                'get {}',
                'list {}',
                'search for {}',
            ],
        }
        
        # Synonym dictionary for common words
        self.synonyms = {
            'flight': ['flights'],
            'flights': ['flight'],
            'show': ['display', 'list', 'get'],
            'from': ['leaving from', 'departing from', 'out of'],
            'to': ['going to', 'arriving at', 'arriving in', 'headed to'],
            'cheapest': ['least expensive', 'lowest cost', 'most affordable'],
            'expensive': ['costly', 'pricey'],
            'early': ['earliest'],
            'late': ['latest'],
            'morning': ['am', 'a.m.'],
            'afternoon': ['pm', 'p.m.'],
            'nonstop': ['direct', 'non-stop', 'without stops'],
            'stop': ['stopover', 'layover'],
            'airline': ['carrier', 'airlines'],
            'cost': ['price', 'fare'],
            'on': ['for'],
            'departure': ['leaving', 'takeoff'],
            'arrival': ['landing', 'getting in'],
        }
        
        # Cities for entity substitution (common cities in flight domain)
        self.cities = [
            'BOSTON', 'ATLANTA', 'DENVER', 'BALTIMORE', 'PHILADELPHIA',
            'SAN FRANCISCO', 'CHICAGO', 'MILWAUKEE', 'TACOMA', 'ORLANDO',
            'MINNEAPOLIS', 'PITTSBURGH', 'TORONTO', 'SAN DIEGO', 'CHARLOTTE',
            'DALLAS', 'FORT WORTH', 'NEWARK', 'KANSAS CITY'
        ]
        
        # Airlines
        self.airlines = ['AA', 'UA', 'US', 'CO', 'DL', 'WN']
        
        # Days of week
        self.days = ['MONDAY', 'TUESDAY', 'WEDNESDAY', 'THURSDAY', 'FRIDAY', 'SATURDAY', 'SUNDAY']
    
    def augment_dataset(self, nl_queries: List[str], sql_queries: List[str], 
                       augmentation_factor: int = 2) -> Tuple[List[str], List[str]]:
        """
        Augment the entire dataset
        
        Args:
            nl_queries: List of natural language queries
            sql_queries: List of corresponding SQL queries
            augmentation_factor: How many augmented versions to create per example
            
        Returns:
            Tuple of (augmented_nl_queries, augmented_sql_queries)
        """
        augmented_nl = []
        augmented_sql = []
        
        # Keep original data
        augmented_nl.extend(nl_queries)
        augmented_sql.extend(sql_queries)
        
        print(f"Augmenting dataset with factor {augmentation_factor}...")
        
        for nl, sql in zip(nl_queries, sql_queries):
            for _ in range(augmentation_factor):
                # Try different augmentation techniques
                aug_nl = nl
                
                # Apply techniques with probability
                if random.random() < 0.6:
                    aug_nl = self.paraphrase(aug_nl)
                
                if random.random() < 0.4:
                    aug_nl = self.synonym_replacement(aug_nl)
                
                if random.random() < 0.3:
                    aug_nl, aug_sql = self.entity_substitution(aug_nl, sql)
                else:
                    aug_sql = sql
                
                # Only add if it's different from original
                if aug_nl != nl or aug_sql != sql:
                    augmented_nl.append(aug_nl)
                    augmented_sql.append(aug_sql)
        
        print(f"Original dataset size: {len(nl_queries)}")
        print(f"Augmented dataset size: {len(augmented_nl)}")
        print(f"Expansion: {len(augmented_nl) / len(nl_queries):.2f}x")
        
        return augmented_nl, augmented_sql
    
    def paraphrase(self, query: str) -> str:
        """Apply paraphrasing patterns to the query"""
        query_lower = query.lower()
        
        for pattern, templates in self.paraphrase_patterns.items():
            match = re.match(pattern, query_lower)
            if match:
                # Extract the content after the pattern
                content = match.group(len(match.groups()))
                # Choose a random template
                template = random.choice(templates)
                return template.format(content)
        
        return query
    
    def synonym_replacement(self, query: str, prob: float = 0.3) -> str:
        """Replace words with synonyms"""
        words = query.lower().split()
        new_words = []
        
        for word in words:
            # Replace with probability
            if word in self.synonyms and random.random() < prob:
                new_words.append(random.choice(self.synonyms[word]))
            else:
                new_words.append(word)
        
        return ' '.join(new_words)
    
    def entity_substitution(self, nl_query: str, sql_query: str) -> Tuple[str, str]:
        """
        Substitute entities (cities, airlines) in both NL and SQL
        This ensures the augmented pair remains valid
        """
        nl_lower = nl_query.lower()
        sql_upper = sql_query
        
        # Find cities in the queries
        found_cities = [city for city in self.cities if city.lower() in nl_lower]
        
        if found_cities and random.random() < 0.5:
            # Pick one city to replace
            old_city = random.choice(found_cities)
            # Pick a different city
            new_city = random.choice([c for c in self.cities if c != old_city])
            
            # Replace in both queries
            nl_new = nl_query.replace(old_city.lower(), new_city.lower())
            nl_new = nl_new.replace(old_city.title(), new_city.title())
            
            sql_new = sql_query.replace(f"'{old_city}'", f"'{new_city}'")
            
            return nl_new, sql_new
        
        # Try airline substitution
        found_airlines = [airline for airline in self.airlines if airline in sql_upper]
        if found_airlines and random.random() < 0.5:
            old_airline = random.choice(found_airlines)
            new_airline = random.choice([a for a in self.airlines if a != old_airline])
            
            # Replace in SQL
            sql_new = sql_query.replace(f"'{old_airline}'", f"'{new_airline}'")
            
            # Replace in NL if airline code appears
            nl_new = nl_query.replace(old_airline, new_airline)
            nl_new = nl_new.replace(old_airline.lower(), new_airline.lower())
            
            return nl_new, sql_new
        
        return nl_query, sql_query


def compute_query_complexity(sql_query: str) -> int:
    """
    Compute a complexity score for an SQL query based on:
    - Number of JOIN operations
    - Number of WHERE clauses
    - Presence of subqueries
    - Presence of aggregation (COUNT, MAX, MIN, etc.)
    - Query length
    
    Returns:
        Complexity score (higher = more complex)
    """
    score = 0
    
    # Count JOINs (implicit and explicit)
    # Implicit joins: multiple tables in FROM clause
    from_match = re.search(r'FROM\s+(.+?)\s+WHERE', sql_query, re.IGNORECASE)
    if from_match:
        tables = from_match.group(1)
        # Count commas (each comma = one additional table = implicit join)
        score += tables.count(',') * 2
    
    # Explicit JOINs
    score += sql_query.upper().count(' JOIN ') * 2
    
    # WHERE clause conditions (count AND/OR)
    score += sql_query.upper().count(' AND ') * 1
    score += sql_query.upper().count(' OR ') * 1
    
    # Subqueries
    score += sql_query.count('( SELECT') * 5
    
    # Aggregations
    aggregations = ['COUNT', 'MAX', 'MIN', 'SUM', 'AVG']
    for agg in aggregations:
        score += sql_query.upper().count(agg) * 3
    
    # GROUP BY / ORDER BY
    score += sql_query.upper().count('GROUP BY') * 2
    score += sql_query.upper().count('ORDER BY') * 1
    
    # DISTINCT
    score += sql_query.upper().count('DISTINCT') * 1
    
    # Query length (normalized)
    score += len(sql_query) // 100
    
    return score


def create_curriculum_stages(nl_queries: List[str], sql_queries: List[str], 
                             num_stages: int = 4) -> List[Tuple[List[str], List[str]]]:
    """
    Create curriculum learning stages by sorting queries by complexity
    
    Args:
        nl_queries: Natural language queries
        sql_queries: SQL queries
        num_stages: Number of curriculum stages
        
    Returns:
        List of (nl_queries, sql_queries) tuples for each stage
    """
    # Compute complexity for each query
    complexities = [(i, compute_query_complexity(sql)) 
                   for i, sql in enumerate(sql_queries)]
    
    # Sort by complexity
    complexities.sort(key=lambda x: x[1])
    
    # Split into stages
    stage_size = len(complexities) // num_stages
    stages = []
    
    print(f"\nCreating {num_stages} curriculum stages:")
    
    for stage_idx in range(num_stages):
        start_idx = 0  # Always start from beginning (cumulative)
        end_idx = (stage_idx + 1) * stage_size
        if stage_idx == num_stages - 1:
            end_idx = len(complexities)  # Include all remaining in last stage
        
        # Get indices for this stage (cumulative - includes all previous stages)
        stage_indices = [complexities[i][0] for i in range(start_idx, end_idx)]
        
        # Get queries for this stage
        stage_nl = [nl_queries[i] for i in stage_indices]
        stage_sql = [sql_queries[i] for i in stage_indices]
        
        # Compute average complexity for this stage
        stage_complexities = [complexities[i][1] for i in range(start_idx, end_idx)]
        avg_complexity = sum(stage_complexities) / len(stage_complexities)
        min_complexity = min(stage_complexities)
        max_complexity = max(stage_complexities)
        
        print(f"  Stage {stage_idx + 1}: {len(stage_nl)} queries "
              f"(complexity: {min_complexity:.1f}-{max_complexity:.1f}, avg: {avg_complexity:.1f})")
        
        stages.append((stage_nl, stage_sql))
    
    return stages


if __name__ == '__main__':
    # Test the augmentation
    test_nl = [
        "show me flights from boston to atlanta",
        "list all flights from denver",
        "what is the cheapest flight from chicago to milwaukee"
    ]
    test_sql = [
        "SELECT flight_id FROM flight WHERE from='BOSTON' AND to='ATLANTA'",
        "SELECT flight_id FROM flight WHERE from='DENVER'",
        "SELECT flight_id FROM flight WHERE from='CHICAGO' AND to='MILWAUKEE' ORDER BY cost"
    ]
    
    augmenter = SQLDataAugmenter()
    aug_nl, aug_sql = augmenter.augment_dataset(test_nl, test_sql, augmentation_factor=2)
    
    print("\n=== Augmentation Examples ===")
    for i, (nl, sql) in enumerate(zip(aug_nl[:10], aug_sql[:10])):
        print(f"{i+1}. NL: {nl}")
        print(f"   SQL: {sql}")
        print()
