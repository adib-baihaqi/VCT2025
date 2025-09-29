import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

class VCTMLPredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_names = []
        self.team_stats = {}
        self.is_trained = False
        
        # VCT Champions Paris 2024 Playoff Teams
        self.playoff_teams = {
            'FNATIC': {'region': 'EMEA', 'seed': 1},
            'DRX': {'region': 'Pacific', 'seed': 2}, 
            'Paper Rex': {'region': 'Pacific', 'seed': 1},
            'G2 Esports': {'region': 'EMEA', 'seed': 2},
            'Team Heretics': {'region': 'EMEA', 'seed': 3},
            'MIBR': {'region': 'Americas', 'seed': 3},
            'NRG': {'region': 'Americas', 'seed': 1},
            'GIANTX': {'region': 'EMEA', 'seed': 4}
        }
        
    def load_and_process_data(self, csv_files):
        """Load multiple CSV files and create training dataset"""
        
        print("Loading and processing match data...")
        all_data = []
        
        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                df['match_date'] = pd.to_datetime(df['match_date'], errors='coerce')
                df = df.dropna(subset=['match_date'])
                
                if len(df) > 0:
                    all_data.append(df)
                    print(f"Loaded {len(df)} rows from {file_path}")
            except Exception as e:
                print(f"Could not load {file_path}: {e}")
                continue
        
        if not all_data:
            raise ValueError("No data files could be loaded!")
        
        combined_data = pd.concat(all_data, ignore_index=True)
        print(f"Total combined data: {len(combined_data)} rows")
        
        processed_data = self._create_training_features(combined_data)
        return processed_data
    
    def _create_training_features(self, df):
        """Convert raw match data into ML training features"""
        
        print("Creating ML features from match data...")
        
        # Clean and standardize data
        df = self._clean_data(df)
        
        # Create team-level statistics for each match
        team_match_stats = df.groupby(['match_id', 'player_team', 'map_winner']).agg({
            'acs': ['mean', 'std', 'max'],
            'rating': ['mean', 'std', 'max'], 
            'adr': ['mean', 'std'],
            'k': ['sum', 'mean'],
            'd': ['sum', 'mean'],
            'a': ['sum', 'mean'],
            'kd_diff': 'sum',
            'kast': 'mean',
            'hs_percent': 'mean',
            'fk': 'sum',
            'fd': 'sum',
            'fk_fd_diff': 'sum'
        }).reset_index()
        
        # Flatten column names
        team_match_stats.columns = ['_'.join(col).strip() if col[1] else col[0] 
                                   for col in team_match_stats.columns.values]
        
        # Create match-level training examples
        matches = []
        for match_id in team_match_stats['match_id'].unique():
            match_data = team_match_stats[team_match_stats['match_id'] == match_id]
            
            if len(match_data) == 2:
                team1_data = match_data.iloc[0]
                team2_data = match_data.iloc[1]
                
                # Target variable: 1 if team1 wins, 0 if team2 wins
                team1_wins = 1 if team1_data['map_winner'] == team1_data['player_team'] else 0
                
                # Feature differences (team1 - team2)
                feature_dict = {
                    'match_id': match_id,
                    'team1': team1_data['player_team'],
                    'team2': team2_data['player_team'],
                    'team1_wins': team1_wins
                }
                
                # Add differential features for ML
                stat_columns = [col for col in team_match_stats.columns 
                               if '_' in col and col not in ['match_id', 'player_team', 'map_winner']]
                
                for col in stat_columns:
                    diff_name = f"diff_{col}"
                    feature_dict[diff_name] = team1_data[col] - team2_data[col]
                
                matches.append(feature_dict)
        
        matches_df = pd.DataFrame(matches)
        print(f"Created {len(matches_df)} training examples")
        
        return matches_df
    
    def _clean_data(self, df):
        """Clean and standardize the input data"""
        
        # Clean percentage columns
        def clean_percentage(series):
            return pd.to_numeric(series.astype(str).str.replace('%', '').str.replace(' ', ''), errors='coerce')
        
        df['kast'] = clean_percentage(df['kast'])
        df['hs_percent'] = clean_percentage(df['hs_percent'])
        
        # Fill missing values
        df = df.fillna({
            'acs': 200, 'rating': 1.0, 'adr': 130, 'k': 15, 'd': 15, 'a': 5,
            'kd_diff': 0, 'kast': 70, 'hs_percent': 25, 'fk': 1, 'fd': 1, 'fk_fd_diff': 0
        })
        
        return df
    
    def train_models(self, training_data):
        """Train multiple ML models and select the best one"""
        
        print("Training ML models...")
        
        # Prepare features and target
        feature_cols = [col for col in training_data.columns if col.startswith('diff_')]
        X = training_data[feature_cols].fillna(0)
        y = training_data['team1_wins']
        
        self.feature_names = feature_cols
        print(f"Training on {len(feature_cols)} features, {len(X)} samples")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features for logistic regression
        self.scalers['standard'] = StandardScaler()
        X_train_scaled = self.scalers['standard'].fit_transform(X_train)
        X_test_scaled = self.scalers['standard'].transform(X_test)
        
        # Define models to train
        models_config = {
            'random_forest': {
                'model': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced'),
                'use_scaling': False
            },
            'gradient_boosting': {
                'model': GradientBoostingClassifier(n_estimators=100, max_depth=6, random_state=42),
                'use_scaling': False
            },
            'logistic_regression': {
                'model': LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000),
                'use_scaling': True
            }
        }
        
        best_score = 0
        best_model_name = None
        
        # Train and evaluate each model
        for name, config in models_config.items():
            model = config['model']
            use_scaling = config['use_scaling']
            
            print(f"Training {name}...")
            
            # Select appropriate data
            X_train_model = X_train_scaled if use_scaling else X_train
            X_test_model = X_test_scaled if use_scaling else X_test
            
            # Train model
            model.fit(X_train_model, y_train)
            
            # Cross-validation
            X_cv = X_train_scaled if use_scaling else X_train
            cv_scores = cross_val_score(model, X_cv, y_train, cv=5)
            avg_cv_score = cv_scores.mean()
            
            # Test accuracy
            test_pred = model.predict(X_test_model)
            test_accuracy = accuracy_score(y_test, test_pred)
            
            # Store results
            self.models[name] = {
                'model': model,
                'cv_score': avg_cv_score,
                'test_accuracy': test_accuracy,
                'use_scaling': use_scaling
            }
            
            print(f"  CV Score: {avg_cv_score:.3f} ")
            print(f"  Test Accuracy: {test_accuracy:.3f}")
            
            # Track best model
            if avg_cv_score > best_score:
                best_score = avg_cv_score
                best_model_name = name
        
        print(f"Best model: {best_model_name} (CV Score: {best_score:.3f})")
        self.best_model_name = best_model_name
        self.is_trained = True
        
        # Show feature importance for tree models
        if best_model_name in ['random_forest', 'gradient_boosting']:
            self._show_feature_importance()
    
    def _show_feature_importance(self):
        """Display the most important features for prediction"""
        
        best_model = self.models[self.best_model_name]['model']
        
        if hasattr(best_model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\nTop 10 Most Important Features ({self.best_model_name}):")
            print("-" * 60)
            for i, (_, row) in enumerate(importance_df.head(10).iterrows()):
                clean_feature = row['feature'].replace('diff_', '').replace('_', ' ')
                print(f"{i+1:2d}. {clean_feature:30} {row['importance']:.3f}")
    
    def calculate_current_team_stats(self, df):
        """Calculate current performance statistics for each team"""
        
        print("Calculating current team statistics...")
        
        # Clean data
        df = df.copy()
        df['match_date'] = pd.to_datetime(df['match_date'], errors='coerce')
        df = df.dropna(subset=['match_date'])
        
        if len(df) == 0:
            print("No valid dates found in data")
            return
        
        print(f"Date range: {df['match_date'].min().date()} to {df['match_date'].max().date()}")
        
        # Use recent data (last 60 days) or all data if insufficient
        try:
            recent_cutoff = df['match_date'].max() - pd.Timedelta(days=60)
            recent_df = df[df['match_date'] >= recent_cutoff]
            
            if len(recent_df) < 100:
                print("Using all available data due to limited recent matches")
                recent_df = df
        except:
            recent_df = df
        
        # Clean the data
        recent_df = self._clean_data(recent_df)
        
        # Calculate team statistics
        team_stats = recent_df.groupby('player_team').agg({
            'acs': ['mean', 'std', 'max'],
            'rating': ['mean', 'std', 'max'],
            'adr': ['mean', 'std'],
            'k': ['sum', 'mean'],
            'd': ['sum', 'mean'],
            'a': ['sum', 'mean'],
            'kd_diff': 'sum',
            'kast': 'mean',
            'hs_percent': 'mean',
            'fk': 'sum',
            'fd': 'sum',
            'fk_fd_diff': 'sum',
            'match_id': 'nunique'
        }).round(3)
        
        # Flatten column names to match training features
        team_stats.columns = ['_'.join(col).strip() for col in team_stats.columns.values]
        
        # Store team statistics
        self.team_stats = team_stats.to_dict('index')
        print(f"Calculated stats for {len(self.team_stats)} teams")
        
        # Show playoff team coverage
        self._check_playoff_team_coverage()
    
    def _check_playoff_team_coverage(self):
        """Check which playoff teams have data available"""
        
        print("\nPlayoff teams data coverage:")
        print("-" * 40)
        
        missing_teams = []
        available_teams = []
        
        for team in self.playoff_teams.keys():
            if team in self.team_stats:
                matches = int(self.team_stats[team]['match_id_nunique'])
                acs = self.team_stats[team]['acs_mean']
                print(f"  {team:15} - {matches:2d} matches, {acs:5.1f} ACS")
                available_teams.append(team)
            else:
                print(f"  {team:15} - NO DATA")
                missing_teams.append(team)
        
        if missing_teams:
            print(f"\nWarning: {len(missing_teams)} playoff teams missing data")
            return False
        
        print(f"\nAll {len(available_teams)} playoff teams have data")
        return True
    
    def predict_match(self, team1, team2):
        """Predict the outcome of a match between two teams"""
        
        if not self.is_trained:
            raise ValueError("Models must be trained first")
        
        if team1 not in self.team_stats or team2 not in self.team_stats:
            print(f"Warning: Missing data for {team1} or {team2}")
            return None
        
        # Create feature vector (differences between teams)
        feature_vector = []
        team1_stats = self.team_stats[team1]
        team2_stats = self.team_stats[team2]
        
        for feature_name in self.feature_names:
            stat_name = feature_name.replace('diff_', '')
            
            if stat_name in team1_stats and stat_name in team2_stats:
                diff = team1_stats[stat_name] - team2_stats[stat_name]
                feature_vector.append(diff)
            else:
                feature_vector.append(0)
        
        # Make prediction using ensemble of all models
        X = np.array(feature_vector).reshape(1, -1)
        predictions = []
        weights = []
        
        for name, model_info in self.models.items():
            model = model_info['model']
            weight = model_info['cv_score']
            use_scaling = model_info['use_scaling']
            
            # Apply scaling if needed
            X_model = self.scalers['standard'].transform(X) if use_scaling else X
            prob = model.predict_proba(X_model)[0][1]
            
            predictions.append(prob)
            weights.append(weight)
        
        # Weighted ensemble prediction
        team1_win_prob = np.average(predictions, weights=weights)
        
        return {
            'team1': team1,
            'team2': team2,
            'team1_win_prob': team1_win_prob,
            'team2_win_prob': 1 - team1_win_prob,
            'predicted_winner': team1 if team1_win_prob > 0.5 else team2,
            'confidence': abs(team1_win_prob - 0.5) * 2
        }
    
    def predict_tournament(self):
        """Predict the complete VCT Champions double-elimination tournament"""
        
        print("VCT CHAMPIONS PARIS 2024 - DOUBLE ELIMINATION TOURNAMENT PREDICTION")
        print("=" * 70)
        
        # UPPER BRACKET
        print(f"\nUPPER BRACKET")
        print("=" * 30)
        
        # Upper Quarterfinals
        print(f"\nUpper Quarterfinals:")
        print("-" * 20)
        
        upper_qf_matches = [
            ("FNATIC", "DRX"),
            ("Paper Rex", "G2 Esports"), 
            ("Team Heretics", "MIBR"),
            ("NRG", "GIANTX")
        ]
        
        upper_qf_winners = []
        upper_qf_losers = []
        
        for team1, team2 in upper_qf_matches:
            pred = self.predict_match(team1, team2)
            if pred:
                winner = pred['predicted_winner']
                loser = team2 if winner == team1 else team1
                win_prob = pred['team1_win_prob'] if winner == team1 else pred['team2_win_prob']
                confidence = pred['confidence']
                
                print(f"{team1:15} vs {team2:15} -> {winner:15} ({win_prob:.1%}, {confidence:.0%} conf)")
                upper_qf_winners.append(winner)
                upper_qf_losers.append(loser)
        
        if len(upper_qf_winners) < 4:
            return None
        
        # Upper Semifinals
        print(f"\nUpper Semifinals:")
        print("-" * 17)
        
        upper_sf_matches = [
            (upper_qf_winners[0], upper_qf_winners[1]),
            (upper_qf_winners[2], upper_qf_winners[3])
        ]
        
        upper_sf_winners = []
        upper_sf_losers = []
        
        for team1, team2 in upper_sf_matches:
            pred = self.predict_match(team1, team2)
            if pred:
                winner = pred['predicted_winner']
                loser = team2 if winner == team1 else team1
                win_prob = pred['team1_win_prob'] if winner == team1 else pred['team2_win_prob']
                confidence = pred['confidence']
                
                print(f"{team1:15} vs {team2:15} -> {winner:15} ({win_prob:.1%}, {confidence:.0%} conf)")
                upper_sf_winners.append(winner)
                upper_sf_losers.append(loser)
        
        if len(upper_sf_winners) < 2:
            return None
        
        # Upper Final
        print(f"\nUpper Final:")
        print("-" * 12)
        
        upper_final_team1, upper_final_team2 = upper_sf_winners[0], upper_sf_winners[1]
        upper_final_pred = self.predict_match(upper_final_team1, upper_final_team2)
        
        if not upper_final_pred:
            return None
        
        upper_champion = upper_final_pred['predicted_winner']
        upper_final_loser = upper_final_team2 if upper_champion == upper_final_team1 else upper_final_team1
        win_prob = upper_final_pred['team1_win_prob'] if upper_champion == upper_final_team1 else upper_final_pred['team2_win_prob']
        confidence = upper_final_pred['confidence']
        
        print(f"{upper_final_team1:15} vs {upper_final_team2:15} -> {upper_champion:15} ({win_prob:.1%}, {confidence:.0%} conf)")
        
        # LOWER BRACKET
        print(f"\n\nLOWER BRACKET")
        print("=" * 30)
        
        # Lower Round 1 (Upper QF losers face each other)
        print(f"\nLower Round 1:")
        print("-" * 14)
        
        lower_r1_matches = [
            (upper_qf_losers[0], upper_qf_losers[1]),
            (upper_qf_losers[2], upper_qf_losers[3])
        ]
        
        lower_r1_winners = []
        
        for team1, team2 in lower_r1_matches:
            pred = self.predict_match(team1, team2)
            if pred:
                winner = pred['predicted_winner']
                win_prob = pred['team1_win_prob'] if winner == team1 else pred['team2_win_prob']
                confidence = pred['confidence']
                
                print(f"{team1:15} vs {team2:15} -> {winner:15} ({win_prob:.1%}, {confidence:.0%} conf)")
                lower_r1_winners.append(winner)
        
        # Lower Round 2 (R1 winners vs Upper SF losers - correct bracket pairing)
        print(f"\nLower Round 2:")
        print("-" * 14)
        
        if len(lower_r1_winners) >= 2 and len(upper_sf_losers) >= 2:
            # Correct bracket pairing based on seeding/bracket position
            lower_r2_matches = [
                (lower_r1_winners[0], upper_sf_losers[1]),  # Cross pairing
                (lower_r1_winners[1], upper_sf_losers[0])   # Cross pairing
            ]
            
            lower_r2_winners = []
            
            for team1, team2 in lower_r2_matches:
                pred = self.predict_match(team1, team2)
                if pred:
                    winner = pred['predicted_winner']
                    win_prob = pred['team1_win_prob'] if winner == team1 else pred['team2_win_prob']
                    confidence = pred['confidence']
                    
                    print(f"{team1:15} vs {team2:15} -> {winner:15} ({win_prob:.1%}, {confidence:.0%} conf)")
                    lower_r2_winners.append(winner)
        
        # Lower Round 3 (R2 winners face each other)
        print(f"\nLower Round 3:")
        print("-" * 14)
        
        if len(lower_r2_winners) >= 2:
            lower_r3_pred = self.predict_match(lower_r2_winners[0], lower_r2_winners[1])
            if lower_r3_pred:
                lower_r3_winner = lower_r3_pred['predicted_winner']
                win_prob = lower_r3_pred['team1_win_prob'] if lower_r3_winner == lower_r2_winners[0] else lower_r3_pred['team2_win_prob']
                confidence = lower_r3_pred['confidence']
                
                print(f"{lower_r2_winners[0]:15} vs {lower_r2_winners[1]:15} -> {lower_r3_winner:15} ({win_prob:.1%}, {confidence:.0%} conf)")
        
        # Lower Final (R3 winner vs Upper Final loser)
        print(f"\nLower Final:")
        print("-" * 12)
        
        if lower_r3_winner and upper_final_loser:
            lower_final_pred = self.predict_match(lower_r3_winner, upper_final_loser)
            if lower_final_pred:
                lower_champion = lower_final_pred['predicted_winner']
                win_prob = lower_final_pred['team1_win_prob'] if lower_champion == lower_r3_winner else lower_final_pred['team2_win_prob']
                confidence = lower_final_pred['confidence']
                
                print(f"{lower_r3_winner:15} vs {upper_final_loser:15} -> {lower_champion:15} ({win_prob:.1%}, {confidence:.0%} conf)")
        
        # GRAND FINAL
        print(f"\n\nGRAND FINAL")
        print("=" * 30)
        
        if upper_champion and lower_champion:
            grand_final_pred = self.predict_match(upper_champion, lower_champion)
            if grand_final_pred:
                tournament_winner = grand_final_pred['predicted_winner']
                win_prob = grand_final_pred['team1_win_prob'] if tournament_winner == upper_champion else grand_final_pred['team2_win_prob']
                confidence = grand_final_pred['confidence']
                
                print(f"{upper_champion:15} vs {lower_champion:15} -> {tournament_winner:15} ({win_prob:.1%}, {confidence:.0%} conf)")
                
                # Special case: If lower bracket team wins, they need to win twice
                if tournament_winner == lower_champion:
                    print(f"\nNote: {lower_champion} (from lower bracket) would need to win 2 maps to reset bracket")
                    print("Assuming they win the bracket reset as well...")
                
                print(f"\nPREDICTED TOURNAMENT CHAMPION: {tournament_winner}")
                print(f"Championship Probability: {win_prob:.1%}")
                print(f"Final Match Confidence: {confidence:.0%}")
                
                return tournament_winner
        
        return None

def main():
    """Main function to run the VCT prediction system"""
    
    predictor = VCTMLPredictor()
    
    # Define possible CSV file locations
    csv_files = [
        'combined_vct_data.csv',
        'Stage 1/combined_vct_data.csv',
        'Stage 2/combined_vct_data.csv',
        'Master Toronto/detailed_matches_player_stats_toronto.csv'
    ]
    
    # Find existing files
    import os
    existing_files = [f for f in csv_files if os.path.exists(f)]
    
    if not existing_files:
        print("Error: No CSV data files found")
        print("Please ensure data files are in the correct location")
        return
    
    print(f"Found {len(existing_files)} data files")
    
    try:
        # Load and process training data
        training_data = predictor.load_and_process_data(existing_files)
        
        # Train ML models
        predictor.train_models(training_data)
        
        # Load raw data for current team statistics
        raw_data = []
        for file in existing_files:
            df = pd.read_csv(file)
            raw_data.append(df)
        combined_raw = pd.concat(raw_data, ignore_index=True)
        
        # Calculate current team performance
        predictor.calculate_current_team_stats(combined_raw)
        
        # Predict the tournament
        champion = predictor.predict_tournament()
        
        print(f"\nPrediction system ready")
        print("Use predictor.predict_match('TEAM1', 'TEAM2') for individual match predictions")
        
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    main()