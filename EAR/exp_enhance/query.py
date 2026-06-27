import pymysql
from collections import defaultdict
from typing import Dict, List
from rall import set_connection
from datetime import datetime
import os
import json

def get_tables(cursor) -> List[str]:
    """Get all table names from the database"""
    cursor.execute("""
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = DATABASE()
    """)
    return [row[0] for row in cursor.fetchall()]

def get_columns(cursor, table_name: str) -> List[str]:
    """Get all column names for a specific table"""
    cursor.execute(f"""
        SELECT column_name 
        FROM information_schema.columns 
        WHERE table_schema = DATABASE() 
        AND table_name = '{table_name}'
    """)
    return [row[0] for row in cursor.fetchall()]

def search_metadata(cursor) -> Dict[str, List[str]]:
    """Search for 'ball mill' and 'ball-milling' in metadata_research_article table"""
    result = defaultdict(list)
    
    query = """
    SELECT docs_id, title, abstract
    FROM metadata_research_article
    WHERE 
        (title LIKE '%ball mill%' OR abstract LIKE '%ball mill%')
        AND
        (title LIKE '%ball-milling%' OR abstract LIKE '%ball-milling%')
    """
    
    cursor.execute(query)
    for docs_id, title, abstract in cursor.fetchall():
        if 'ball mill' in title.lower() or 'ball-milling' in title.lower():
            result[docs_id].append('metadata_research_article.title')
        if 'ball mill' in abstract.lower() or 'ball-milling' in abstract.lower():
            result[docs_id].append('metadata_research_article.abstract')
    
    return dict(result)

def search_milling(cursor) -> Dict[str, List[str]]:
    """Search for 'ball mill' and 'ball-milling' in all tables and columns"""
    result = defaultdict(list)
    tables = ['K_preparation', 'K_characterization', 'K_mechanism', 'K_theoretical_modeling']
    
    for table in tables:
        # Skip system tables or tables without docs_id
        cursor.execute(f"""
            SELECT COUNT(*) 
            FROM information_schema.columns 
            WHERE table_schema = DATABASE() 
            AND table_name = '{table}' 
            AND column_name = 'docs_id'
        """)
        if cursor.fetchone()[0] == 0:
            continue
            
        columns = get_columns(cursor, table)
        search_columns = []
        
        for column in columns:
            # Skip docs_id column in search but include it in results
            if column != 'docs_id':
                search_columns.append(f"""
                    ({column} LIKE '%ball mill%' OR {column} LIKE '%ball-milling%')
                """)
        
        if search_columns:
            query = f"""
                SELECT 
                    docs_id, 
                    '{table}' as table_name, 
                    CONCAT_WS(',', 
                        {', '.join(f"IF(({col} LIKE '%ball mill%' OR {col} LIKE '%ball-milling%'), '{col}', NULL)" 
                        for col in columns if col != 'docs_id')}
                    ) as matching_columns
                FROM {table}
                WHERE {' OR '.join(search_columns)}
            """
            
            cursor.execute(query)
            for docs_id, table_name, matching_columns in cursor.fetchall():
                if matching_columns:  # Some columns might be NULL
                    for col in matching_columns.split(','):
                        if col:  # Skip empty strings
                            result[docs_id].append(f"{table_name}.{col}")
    
    return dict(result)

def merge_results(kb_results: Dict[str, List[str]], metadata_results: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Merge knowledge base and metadata results"""
    merged = defaultdict(list)
    
    # Merge all results
    for results in [kb_results, metadata_results]:
        for docs_id, locations in results.items():
            merged[docs_id].extend(locations)
    
    # Remove duplicates for each docs_id
    for docs_id in merged:
        merged[docs_id] = list(set(merged[docs_id]))
    
    # Sort the dictionary by number of locations (descending)
    sorted_merged = dict(sorted(
        merged.items(),
        key=lambda x: (-len(x[1]), x[0])  # Sort by location count (desc) then docs_id
    ))
    
    return sorted_merged

def save_location_counts(results: Dict[str, List[str]]) -> str:
    """Save location counts as JSON"""
    # Create results directory if it doesn't exist
    if not os.path.exists('results'):
        os.makedirs('results')
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'results/ball_mill_location_counts_{timestamp}.json'
    
    # Create location counts dictionary
    location_counts = {docs_id: len(locations) for docs_id, locations in results.items()}
    
    # Save as JSON
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(location_counts, f, indent=2)
    
    return filename

def save_results(results: Dict[str, List[str]]):
    """Save search results to a txt file"""
    # Create results directory if it doesn't exist
    if not os.path.exists('results'):
        os.makedirs('results')
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'results/ball_mill_search_{timestamp}.txt'
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("Ball Mill and Ball-Milling Search Results\n")
        f.write("=" * 50 + "\n")
        
        if not results:
            f.write("\nNo matches found.\n")
        else:
            for docs_id, locations in results.items():
                f.write(f"\nDocument ID: {docs_id}\n")
                f.write(f"Found in ({len(locations)} locations):\n")
                for location in locations:
                    f.write(f"  - {location}\n")
                f.write("-" * 50 + "\n")
    
    return filename

def main():
    with set_connection() as conn:
        with conn.cursor() as cursor:
            # Search in knowledge base tables
            kb_results = search_milling(cursor)
            
            # Search in metadata table
            metadata_results = search_metadata(cursor)
            
            # Merge and sort results
            final_results = merge_results(kb_results, metadata_results)
            
            # Save detailed results to txt file
            output_file = save_results(final_results)
            
            # Save location counts to JSON
            json_file = save_location_counts(final_results)
            
            # Print results summary
            print("\nSearch Results:")
            print("=" * 50)
            print(f"\nTotal documents found: {len(final_results)}")
            print(f"Detailed results saved to: {output_file}")
            print(f"Location counts saved to: {json_file}")

if __name__ == "__main__":
    main()