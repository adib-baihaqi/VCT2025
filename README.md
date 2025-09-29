# VCT Champions 2025 Match Prediction Model

A machine learning system to predict match outcomes for Valorant Champions Tour 2025 playoffs using ensemble methods and historical performance data.

## Overview

This project analyzes 6,000+ professional VALORANT match records to predict tournament outcomes using statistical modeling and machine learning. The model achieved 75.6% cross-validation accuracy in predicting match winners.

## Features

- **Multi-Region Data Processing**: Aggregates match data from Americas, EMEA, Pacific, and China qualifiers
- **Feature Engineering**: Creates 13 differential features comparing team performance metrics
- **Ensemble Learning**: Combines Random Forest, Gradient Boosting, and Logistic Regression models
- **Tournament Simulation**: Predicts complete double-elimination bracket including upper/lower brackets
- **Cross-Validation**: Uses 5-fold CV to ensure model reliability and prevent overfitting

## Tech Stack

- **Python 3.x**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning algorithms and tools

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/vct-prediction.git
cd vct-prediction

# Install required packages
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8 or higher
- pandas >= 2.0.0
- numpy >= 1.24.0
- scikit-learn >= 1.3.0

## Data

Dataset from [Piyush Kumar on Kaggle](https://www.kaggle.com/datasets/piyushkumar/vct-dataset)

Download and place CSV files in:
- `Stage 1/combined_vct_data.csv`
- `Stage 2/combined_vct_data.csv`
- `Master Toronto/detailed_matches_player_stats_toronto.csv`

## Usage

```python
# Run the prediction system
python vct_ml_predictor.py

# For individual match predictions
predictor.predict_match('FNATIC', 'Paper Rex')

# For complete tournament simulation
predictor.predict_tournament()
```

## Model Architecture

### Feature Engineering
Creates differential features by comparing team statistics:
- ACS (Average Combat Score) differences
- Rating and ADR (Average Damage per Round) gaps
- K/D ratios and differentials
- First kill success rates (FK/FD)
- KAST percentages
- Clutch performance metrics
- Headshot accuracy

### ML Pipeline
1. **Data Cleaning**: Handle missing values and standardize formats
2. **Feature Creation**: Generate team-level differential features
3. **Model Training**: Train three algorithms with cross-validation
4. **Ensemble Prediction**: Weighted average based on CV scores

### Models
- **Random Forest**: 100 estimators, max depth 10
- **Gradient Boosting**: 100 estimators, max depth 6
- **Logistic Regression**: Balanced class weights, 1000 iterations

## Results

### Model Performance
- **Cross-Validation Score**: 75.6%
- **Best Model**: Gradient Boosting
- **Training Samples**: 197 match-level comparisons
- **Features**: 20 differential metrics

### VCT Champions 2025 Predictions

**Predicted Champion**: Paper Rex (82.4% probability)

**Upper Bracket Quarterfinals:**
- FNATIC over DRX (73.9%)
- Paper Rex over G2 Esports (82.4%)
- Team Heretics over MIBR (91.1%)
- NRG over GIANTX (94.7%)

Full tournament bracket predictions available in output logs.

## Limitations

This model has several important limitations:

- **No Real-Time Factors**: Cannot account for player condition, mental state, or day-of-match performance
- **Team Chemistry**: Historical stats don't capture team synergy or communication
- **Meta Shifts**: Rapid game updates can invalidate historical patterns
- **Clutch Moments**: Individual high-pressure plays can't be predicted from averages
- **Sample Size**: Limited to available match data, may not capture all team capabilities

Predictions should be viewed as statistical probabilities, not certainties.

## Project Structure

```
vct-prediction/
├── vct_ml_predictor.py          # Main prediction system
├── Stage 1/
│   └── combined_vct_data.csv    # Regional data
├── Stage 2/
│   └── combined_vct_data.csv    # Champions data
└── Master Toronto/
    └── detailed_matches_player_stats_toronto.csv
```


## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

MIT License

## Acknowledgments

- Dataset from [Piyush Kumar on Kaggle](https://www.kaggle.com/datasets/piyushkumar/vct-dataset)
- Inspired by sports analytics and esports prediction research
- Built as a weekend project combining ML with VALORANT esports

## Contact

Feel free to reach out for questions or collaboration opportunities.

---

**Disclaimer**: This is an experimental project for educational purposes. Predictions are based on historical data and should not be used for gambling or financial decisions.
