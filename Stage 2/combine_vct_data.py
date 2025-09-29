import pandas as pd
import numpy as np
from pathlib import Path

def combine_regional_vct_data(file_paths, output_filename='combined_vct_data.csv'):
    """
    Combine VCT regional data from multiple CSV files into one master dataset.
    
    Args:
        file_paths (dict): Dictionary with region names as keys and file paths as values
        output_filename (str): Name for the combined output file
    
    Returns:
        pd.DataFrame: Combined dataset with region column added
    """
    
    combined_data = []
    
    for region, file_path in file_paths.items():
        print(f"Processing {region} data...")
        
        try:
            # Read the CSV file
            df = pd.read_csv(file_path)
            
            # Add region column
            df['region'] = region
            
            # Standardize data types (handle the mixed int/float issue)
            # Convert numeric columns to consistent types
            numeric_columns = ['acs', 'k', 'd', 'a', 'adr', 'fk', 'fd']
            for col in numeric_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Convert date column to datetime
            if 'match_date' in df.columns:
                df['match_date'] = pd.to_datetime(df['match_date'], errors='coerce')
            
            # Clean percentage columns (remove % sign if present)
            percentage_columns = ['kast', 'hs_percent']
            for col in percentage_columns:
                if col in df.columns:
                    df[col] = df[col].astype(str).str.replace('%', '').str.replace(' ', '')
            
            combined_data.append(df)
            print(f"✓ {region}: {len(df)} rows added")
            
        except Exception as e:
            print(f"✗ Error processing {region}: {str(e)}")
            continue
    
    if not combined_data:
        raise ValueError("No data files were successfully processed")
    
    # Combine all dataframes
    print("\nCombining all regional data...")
    final_df = pd.concat(combined_data, ignore_index=True)
    
    # Sort by date and match_id for consistency
    final_df = final_df.sort_values(['match_date', 'match_id', 'player_team'], 
                                   na_position='last').reset_index(drop=True)
    
    # Save combined data
    final_df.to_csv(output_filename, index=False)
    print(f"✓ Combined data saved to {output_filename}")
    print(f"✓ Total rows: {len(final_df)}")
    print(f"✓ Date range: {final_df['match_date'].min()} to {final_df['match_date'].max()}")
    
    return final_df

def get_team_acs_summary(df, recent_matches_only=True, top_n=16):
    """
    Calculate team ACS averages for playoff predictions.
    
    Args:
        df: Combined dataframe
        recent_matches_only: If True, focus on most recent matches
        top_n: Number of top teams to show
    
    Returns:
        pd.DataFrame: Team ACS summary sorted by performance
    """
    
    # Filter for recent data if requested
    if recent_matches_only and 'match_date' in df.columns:
        # Get data from last 30 days or latest available
        latest_date = df['match_date'].max()
        cutoff_date = latest_date - pd.Timedelta(days=30)
        df_filtered = df[df['match_date'] >= cutoff_date]
        print(f"Using recent data from {cutoff_date.date()} onwards")
    else:
        df_filtered = df.copy()
    
    # Calculate team ACS averages
    team_stats = df_filtered.groupby(['player_team', 'region']).agg({
        'acs': 'mean',
        'rating': 'mean',
        'k': 'mean',
        'd': 'mean',
        'adr': 'mean',
        'match_id': 'nunique'  # Number of matches played
    }).round(2)
    
    team_stats.columns = ['avg_acs', 'avg_rating', 'avg_kills', 'avg_deaths', 'avg_adr', 'matches_played']
    team_stats = team_stats.reset_index()
    
    # Sort by ACS and get top teams
    team_stats = team_stats.sort_values('avg_acs', ascending=False)
    
    return team_stats.head(top_n)

# Usage example:
if __name__ == "__main__":
    
    # Auto-detect your CSV files in Stage 1 folder
    import os
    import glob
    
    # Check different possible locations
    possible_paths = [
        "Stage 1/*.csv",  # If running from VCT Champions folder
        "detailed_matches_player_stats*.csv",  # If running from Stage 1 folder
        "*/detailed_matches_player_stats*.csv"  # If files are in subfolders
    ]
    
    csv_files = []
    for path_pattern in possible_paths:
        csv_files.extend(glob.glob(path_pattern))
    
    regional_files = {}
    for file in csv_files:
        filename = os.path.basename(file).lower()
        if 'americas' in filename:
            regional_files['Americas'] = file
        elif 'china' in filename:
            regional_files['China'] = file
        elif 'emea' in filename:
            regional_files['EMEA'] = file
        elif 'pacific' in filename:
            regional_files['Pacific'] = file
    
    print(f"Searching in paths: {possible_paths}")
    print(f"Found files: {regional_files}")
    
    if not regional_files:
        print("❌ No matching CSV files found!")
        print("Current directory:", os.getcwd())
        print("Available files:", glob.glob("*"))
        print("Available files in Stage 1:", glob.glob("Stage 1/*") if os.path.exists("Stage 1") else "Stage 1 folder not found")
        exit()
    
    # Combine the data
    print("=== VCT Champions Data Pipeline ===\n")
    combined_df = combine_regional_vct_data(regional_files)
    
    # Get team rankings for playoff prediction
    print("\n=== Top Teams by ACS (Recent Form) ===")
    top_teams = get_team_acs_summary(combined_df, recent_matches_only=True, top_n=16)
    print(top_teams)
    
    # Show regional distribution
    print("\n=== Regional Distribution ===")
    regional_summary = combined_df.groupby('region').agg({
        'player_team': 'nunique',
        'match_id': 'nunique',
        'acs': 'mean'
    }).round(2)
    regional_summary.columns = ['unique_teams', 'matches', 'avg_acs']
    print(regional_summary)
    
    print("\n🏆 Ready for VCT Champions playoff predictions!")
    print("📊 Use 'combined_vct_data.csv' for your analysis")