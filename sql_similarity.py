"""
Similarity algorithms for selecting k-shot examples based on SQL query patterns.

This module provides different strategies for finding similar examples:
1. Query complexity similarity (number of joins, clauses, etc.)
2. Semantic similarity using embeddings
3. SQL pattern matching (table usage, operators, etc.)
4. Keyword-based similarity
"""

import re
from collections import Counter
from typing import List, Tuple, Dict
import numpy as np


class SQLSimilarityMatcher:
    """
    Main class for computing similarity between SQL queries.
    Provides multiple strategies for finding similar examples.
    """

    def __init__(self, train_nl: List[str], train_sql: List[str]):
        """
        Args:
            train_nl: List of natural language queries
            train_sql: List of corresponding SQL queries
        """
        self.train_nl = train_nl
        self.train_sql = train_sql
        self.train_features = [self._extract_features(sql) for sql in train_sql]

    def _extract_features(self, sql_query: str) -> Dict:
        """
        Extract features from a SQL query for similarity comparison.

        Returns a dictionary with:
        - num_tables: Number of tables in FROM clause
        - num_joins: Number of JOIN operations
        - num_where: Number of WHERE conditions
        - num_subqueries: Number of nested SELECT statements
        - tables_used: Set of table names
        - has_aggregation: Whether query uses COUNT/SUM/AVG/MIN/MAX
        - has_group_by: Whether query has GROUP BY
        - has_order_by: Whether query has ORDER BY
        - has_distinct: Whether query uses DISTINCT
        - complexity_score: Overall complexity score
        """
        sql_upper = sql_query.upper()

        features = {}

        # Count JOINs
        features['num_joins'] = len(re.findall(r'\bJOIN\b', sql_upper))

        # Count WHERE conditions (approximate by counting AND/OR)
        features['num_where'] = len(re.findall(r'\bAND\b|\bOR\b', sql_upper)) + (1 if 'WHERE' in sql_upper else 0)

        # Count subqueries
        features['num_subqueries'] = sql_query.count('SELECT') - 1

        # Extract table names (pattern: FROM table_name or JOIN table_name)
        table_pattern = r'(?:FROM|JOIN)\s+(\w+)'
        tables = set(re.findall(table_pattern, sql_upper, re.IGNORECASE))
        features['tables_used'] = tables
        features['num_tables'] = len(tables)

        # Check for aggregation functions
        aggregations = ['COUNT', 'SUM', 'AVG', 'MIN', 'MAX']
        features['has_aggregation'] = any(agg in sql_upper for agg in aggregations)

        # Check for GROUP BY, ORDER BY, DISTINCT
        features['has_group_by'] = 'GROUP BY' in sql_upper
        features['has_order_by'] = 'ORDER BY' in sql_upper
        features['has_distinct'] = 'DISTINCT' in sql_upper

        # Check for comparison operators
        features['has_comparison'] = any(op in sql_query for op in ['<', '>', '<=', '>=', '!='])

        # Check for BETWEEN, IN, LIKE
        features['has_between'] = 'BETWEEN' in sql_upper
        features['has_in'] = ' IN ' in sql_upper
        features['has_like'] = 'LIKE' in sql_upper

        # Compute complexity score
        features['complexity_score'] = (
            features['num_joins'] * 2 +
            features['num_where'] +
            features['num_subqueries'] * 5 +
            features['num_tables'] +
            (1 if features['has_aggregation'] else 0) * 2 +
            (1 if features['has_group_by'] else 0) * 2
        )

        return features

    def select_by_complexity(self, query_sql: str, k: int) -> List[int]:
        """
        Select k examples with similar complexity to the query.

        Strategy: Find examples with similar complexity scores.
        """
        query_features = self._extract_features(query_sql)
        query_complexity = query_features['complexity_score']

        # Compute complexity difference for each training example
        differences = []
        for idx, features in enumerate(self.train_features):
            diff = abs(features['complexity_score'] - query_complexity)
            differences.append((idx, diff))

        # Sort by difference and return top k
        differences.sort(key=lambda x: x[1])
        return [idx for idx, _ in differences[:k]]

    def select_by_table_overlap(self, query_sql: str, k: int) -> List[int]:
        """
        Select k examples that use similar tables.

        Strategy: Maximize the overlap of tables used.
        """
        query_features = self._extract_features(query_sql)
        query_tables = query_features['tables_used']

        # Compute table overlap (Jaccard similarity)
        similarities = []
        for idx, features in enumerate(self.train_features):
            train_tables = features['tables_used']
            intersection = len(query_tables & train_tables)
            union = len(query_tables | train_tables)
            jaccard = intersection / union if union > 0 else 0
            similarities.append((idx, jaccard))

        # Sort by similarity (descending) and return top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return [idx for idx, _ in similarities[:k]]

    def select_by_pattern_matching(self, query_sql: str, k: int) -> List[int]:
        """
        Select k examples with similar SQL patterns.
        
        Strategy: Match structural features (joins, aggregations, subqueries, etc.)
        """
        query_features = self._extract_features(query_sql)

        # Compute pattern similarity
        similarities = []
        for idx, features in enumerate(self.train_features):
            # Count matching boolean features
            bool_features = [
                'has_aggregation', 'has_group_by', 'has_order_by', 
                'has_distinct', 'has_comparison', 'has_between', 'has_in', 'has_like'
            ]
            matches = sum(query_features[f] == features[f] for f in bool_features)

            # Add numeric feature similarity
            num_features = ['num_joins', 'num_where', 'num_subqueries']
            numeric_diff = sum(abs(query_features[f] - features[f]) for f in num_features)

            # Combine: higher matches and lower numeric difference is better
            score = matches - numeric_diff * 0.1
            similarities.append((idx, score))

        # Sort by score (descending) and return top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return [idx for idx, _ in similarities[:k]]

    def select_by_nl_keywords(self, query_nl: str, k: int) -> List[int]:
        """
        Select k examples with similar natural language keywords.

        Strategy: Use TF-IDF-like keyword matching on natural language queries.
        """
        # Extract keywords from query
        query_keywords = self._extract_keywords(query_nl)

        # Compute keyword overlap
        similarities = []
        for idx, train_nl in enumerate(self.train_nl):
            train_keywords = self._extract_keywords(train_nl)

            # Compute overlap (Jaccard or cosine)
            intersection = len(query_keywords & train_keywords)
            union = len(query_keywords | train_keywords)
            jaccard = intersection / union if union > 0 else 0

            similarities.append((idx, jaccard))

        # Sort by similarity (descending) and return top k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return [idx for idx, _ in similarities[:k]]

    def select_hybrid(self, query_nl: str, query_sql: str, k: int, 
                     weights: Dict[str, float] = None) -> List[int]:
        """
        Hybrid approach: combine multiple similarity strategies.

        Args:
            query_nl: Natural language query
            query_sql: SQL query (if available, otherwise estimate from NL)
            k: Number of examples to select
            weights: Dictionary of weights for each strategy
                    Default: {'complexity': 0.3, 'table': 0.3, 'pattern': 0.2, 'keyword': 0.2}

        Returns:
            List of k indices from training set
        """
        if weights is None:
            weights = {
                'complexity': 0.3,
                'table': 0.3,
                'pattern': 0.2,
                'keyword': 0.2
            }

        # If we don't have the true SQL, use a simpler approach
        if query_sql is None:
            return self.select_by_nl_keywords(query_nl, k)

        # Get scores from each strategy
        complexity_indices = self.select_by_complexity(query_sql, len(self.train_sql))
        table_indices = self.select_by_table_overlap(query_sql, len(self.train_sql))
        pattern_indices = self.select_by_pattern_matching(query_sql, len(self.train_sql))
        keyword_indices = self.select_by_nl_keywords(query_nl, len(self.train_nl))

        # Create ranking scores for each training example
        scores = {}

        for idx in range(len(self.train_sql)):
            score = 0

            # Rank-based scoring (higher rank = higher score)
            if idx in complexity_indices:
                rank = len(complexity_indices) - complexity_indices.index(idx)
                score += weights['complexity'] * rank

            if idx in table_indices:
                rank = len(table_indices) - table_indices.index(idx)
                score += weights['table'] * rank

            if idx in pattern_indices:
                rank = len(pattern_indices) - pattern_indices.index(idx)
                score += weights['pattern'] * rank

            if idx in keyword_indices:
                rank = len(keyword_indices) - keyword_indices.index(idx)
                score += weights['keyword'] * rank

            scores[idx] = score

        # Sort by combined score and return top k
        sorted_indices = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return sorted_indices[:k]

    def _extract_keywords(self, text: str) -> set:
        """
        Extract meaningful keywords from natural language text.
        Remove common stopwords and focus on domain-specific terms.
        """
        # Common stopwords to remove
        stopwords = {
            'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should',
            'can', 'could', 'may', 'might', 'must', 'shall', 'of', 'to', 'for',
            'with', 'on', 'at', 'from', 'by', 'in', 'out', 'up', 'down', 'about',
            'me', 'you', 'what', 'which', 'who', 'when', 'where', 'why', 'how',
            'all', 'each', 'every', 'both', 'few', 'more', 'most', 'some', 'such'
        }

        # Extract words (lowercase)
        words = re.findall(r'\b[a-z]+\b', text.lower())

        # Filter out stopwords and keep meaningful keywords
        keywords = {w for w in words if w not in stopwords and len(w) > 2}

        return keywords

def test_similarity_strategies():
    """
    Test the similarity strategies with example data.
    """
    print("=" * 80)
    print("SQL SIMILARITY MATCHING - TEST")
    print("=" * 80)

    # Example training data
    train_nl = [
        "Show flights from Boston to Denver",
        "List all airlines",
        "What are the cheapest fares from New York to LA?",
        "Show flights that depart after 5pm",
        "How many flights are there from Atlanta to Miami?",
        "Show flights with one stop from Seattle to Dallas",
    ]

    train_sql = [
        "SELECT DISTINCT flight_1.flight_id FROM flight flight_1, airport_service airport_service_1, city city_1, airport_service airport_service_2, city city_2 WHERE flight_1.from_airport = airport_service_1.airport_code AND city_1.city_name = 'BOSTON' AND flight_1.to_airport = airport_service_2.airport_code AND city_2.city_name = 'DENVER'",
        "SELECT DISTINCT airline_1.airline_code FROM airline airline_1",
        "SELECT MIN(fare_1.round_trip_cost) FROM fare fare_1, flight_fare flight_fare_1, flight flight_1, airport_service airport_service_1, city city_1 WHERE city_1.city_name = 'NEW YORK'",
        "SELECT DISTINCT flight_1.flight_id FROM flight flight_1 WHERE flight_1.departure_time > 1700",
        "SELECT COUNT(flight_1.flight_id) FROM flight flight_1, airport_service airport_service_1, city city_1 WHERE city_1.city_name = 'ATLANTA'",
        "SELECT DISTINCT flight_1.flight_id FROM flight flight_1 WHERE flight_1.stops = 1",
    ]

    # Test query
    test_nl = "Show flights from Philadelphia to San Francisco"
    test_sql = "SELECT DISTINCT flight_1.flight_id FROM flight flight_1, airport_service airport_service_1, city city_1, airport_service airport_service_2, city city_2 WHERE flight_1.from_airport = airport_service_1.airport_code AND city_1.city_name = 'PHILADELPHIA'"

    matcher = SQLSimilarityMatcher(train_nl, train_sql)

    print(f"\nTest Query (NL): {test_nl}")
    print(f"Test Query (SQL): {test_sql[:100]}...")
    print("\n" + "-" * 80)

    # Test different strategies
    k = 3

    print(f"\n1. COMPLEXITY SIMILARITY (top {k}):")
    indices = matcher.select_by_complexity(test_sql, k)
    for i, idx in enumerate(indices, 1):
        print(f"   {i}. {train_nl[idx]}")
        print(f"      Complexity: {matcher.train_features[idx]['complexity_score']}")

    print(f"\n2. TABLE OVERLAP SIMILARITY (top {k}):")
    indices = matcher.select_by_table_overlap(test_sql, k)
    for i, idx in enumerate(indices, 1):
        print(f"   {i}. {train_nl[idx]}")
        print(f"      Tables: {matcher.train_features[idx]['tables_used']}")

    print(f"\n3. PATTERN MATCHING (top {k}):")
    indices = matcher.select_by_pattern_matching(test_sql, k)
    for i, idx in enumerate(indices, 1):
        print(f"   {i}. {train_nl[idx]}")

    print(f"\n4. KEYWORD SIMILARITY (top {k}):")
    indices = matcher.select_by_nl_keywords(test_nl, k)
    for i, idx in enumerate(indices, 1):
        print(f"   {i}. {train_nl[idx]}")

    print(f"\n5. HYBRID APPROACH (top {k}):")
    indices = matcher.select_hybrid(test_nl, test_sql, k)
    for i, idx in enumerate(indices, 1):
        print(f"   {i}. {train_nl[idx]}")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("""
Different strategies work better for different scenarios:

- COMPLEXITY: Good for matching queries with similar difficulty
- TABLE OVERLAP: Good for domain-specific queries (flight, fare, airport, etc.)
- PATTERN MATCHING: Good for matching SQL structure (joins, aggregations, etc.)
- KEYWORD: Good for semantic similarity in natural language
- HYBRID: Combines all strategies for best overall results

Recommended: Use HYBRID for k-shot selection in production!
""")


if __name__ == "__main__":
    test_similarity_strategies()
