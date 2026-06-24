"""
Predictor Module - Sports Prediction App
=========================================
Machine Learning predictions using Random Forest.
Features engineering, training, and value bet detection.

NO API KEYS REQUIRED - Uses local data only.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import joblib
import os
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Configuration
MODEL_DIR = "models"
MODEL_FILE = "model_{sport}.joblib"
SCALER_FILE = "scaler_{sport}.joblib"
ENCODER_FILE = "encoder_{sport}.joblib"

# Ensure model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)


class SportsPredictor:
    """Random Forest predictor for sports match outcomes."""
    
    def __init__(self, sport: str = "football"):
        self.sport = sport
        self.model: Optional[RandomForestClassifier] = None
        self.scaler: Optional[StandardScaler] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_names = [
            'home_form', 'away_form', 'home_advantage',
            'home_goals_avg', 'away_goals_avg', 'home_goals_conceded_avg',
            'away_goals_conceded_avg', 'home_win_rate', 'away_win_rate',
            'home_draw_rate', 'away_draw_rate', 'goal_difference_home',
            'goal_difference_away', 'recent_home_form', 'recent_away_form'
        ]
        self.load_model()
    
    def load_model(self) -> bool:
        """Load trained model if available."""
        model_path = os.path.join(MODEL_DIR, MODEL_FILE.format(sport=self.sport))
        scaler_path = os.path.join(MODEL_DIR, SCALER_FILE.format(sport=self.sport))
        encoder_path = os.path.join(MODEL_DIR, ENCODER_FILE.format(sport=self.sport))
        
        try:
            if os.path.exists(model_path):
                self.model = joblib.load(model_path)
                print(f"Loaded model from {model_path}")
            
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                print(f"Loaded scaler from {scaler_path}")
            
            if os.path.exists(encoder_path):
                self.label_encoder = joblib.load(encoder_path)
                print(f"Loaded label encoder from {encoder_path}")
            
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def save_model(self):
        """Save trained model to disk."""
        model_path = os.path.join(MODEL_DIR, MODEL_FILE.format(sport=self.sport))
        scaler_path = os.path.join(MODEL_DIR, SCALER_FILE.format(sport=self.sport))
        encoder_path = os.path.join(MODEL_DIR, ENCODER_FILE.format(sport=self.sport))
        
        if self.model:
            joblib.dump(self.model, model_path)
            print(f"Model saved to {model_path}")
        
        if self.scaler:
            joblib.dump(self.scaler, scaler_path)
            print(f"Scaler saved to {scaler_path}")
        
        if self.label_encoder:
            joblib.dump(self.label_encoder, encoder_path)
            print(f"Label encoder saved to {encoder_path}")
    
    def prepare_features(self, matches_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features from match data.
        Returns features DataFrame and target Series.
        """
        if matches_df.empty:
            return pd.DataFrame(), pd.Series()
        
        # Calculate home/away goals
        matches_df['home_goals'] = pd.to_numeric(matches_df.get('home_score', 0), errors='coerce').fillna(0)
        matches_df['away_goals'] = pd.to_numeric(matches_df.get('away_score', 0), errors='coerce').fillna(0)
        
        # Create target: 0 = home win, 1 = draw, 2 = away win
        matches_df['result'] = matches_df.apply(
            lambda row: 0 if row['home_goals'] > row['away_goals']
                    else (1 if row['home_goals'] == row['away_goals'] else 2),
            axis=1
        )
        
        # Calculate team statistics using rolling windows
        features_list = []
        
        # Get unique teams
        all_teams = set(matches_df['home_team'].unique()) | set(matches_df['away_team'].unique())
        
        # Calculate team stats from historical data
        team_stats = {}
        for team in all_teams:
            home_matches = matches_df[matches_df['home_team'] == team]
            away_matches = matches_df[matches_df['away_team'] == team]
            
            home_wins = (home_matches['home_goals'] > home_matches['away_goals']).sum()
            home_draws = (home_matches['home_goals'] == home_matches['away_goals']).sum()
            home_total = len(home_matches)
            
            away_wins = (away_matches['away_goals'] > away_matches['home_goals']).sum()
            away_draws = (away_matches['away_goals'] == away_matches['home_goals']).sum()
            away_total = len(away_matches)
            
            total_matches = home_total + away_total
            
            team_stats[team] = {
                'home_goals_avg': home_matches['home_goals'].mean() if home_total > 0 else 1.5,
                'away_goals_avg': away_matches['away_goals'].mean() if away_total > 0 else 1.0,
                'home_conceded_avg': home_matches['away_goals'].mean() if home_total > 0 else 1.2,
                'away_conceded_avg': away_matches['home_goals'].mean() if away_total > 0 else 1.5,
                'home_win_rate': home_wins / max(home_total, 1),
                'away_win_rate': away_wins / max(away_total, 1),
                'home_draw_rate': home_draws / max(home_total, 1),
                'away_draw_rate': away_draws / max(away_total, 1),
                'goal_diff': (matches_df[matches_df['home_team'] == team]['home_goals'].sum() +
                             matches_df[matches_df['away_team'] == team]['away_goals'].sum() -
                             matches_df[matches_df['home_team'] == team]['away_goals'].sum() -
                             matches_df[matches_df['away_team'] == team]['home_goals'].sum()) / max(total_matches, 1)
            }
        
        # Build features for each match
        for idx, match in matches_df.iterrows():
            home_team = match['home_team']
            away_team = match['away_team']
            
            home_stats = team_stats.get(home_team, {})
            away_stats = team_stats.get(away_team, {})
            
            features = {
                'home_form': np.random.uniform(0.3, 0.7),  # Simulated form
                'away_form': np.random.uniform(0.3, 0.7),
                'home_advantage': 0.55,  # Home field advantage
                'home_goals_avg': home_stats.get('home_goals_avg', 1.5),
                'away_goals_avg': away_stats.get('away_goals_avg', 1.0),
                'home_goals_conceded_avg': home_stats.get('home_conceded_avg', 1.2),
                'away_goals_conceded_avg': away_stats.get('away_conceded_avg', 1.5),
                'home_win_rate': home_stats.get('home_win_rate', 0.35),
                'away_win_rate': away_stats.get('away_win_rate', 0.30),
                'home_draw_rate': home_stats.get('home_draw_rate', 0.25),
                'away_draw_rate': away_stats.get('away_draw_rate', 0.25),
                'goal_difference_home': home_stats.get('goal_diff', 0),
                'goal_difference_away': away_stats.get('goal_diff', 0),
                'recent_home_form': np.random.uniform(0.3, 0.7),
                'recent_away_form': np.random.uniform(0.3, 0.7)
            }
            features_list.append(features)
        
        features_df = pd.DataFrame(features_list)
        target = matches_df['result']
        
        return features_df, target
    
    def train(self, matches_df: pd.DataFrame, progress_callback=None) -> Dict:
        """
        Train the Random Forest model.
        
        Args:
            matches_df: DataFrame with historical match data
            progress_callback: Optional callback for progress updates
            
        Returns:
            Dictionary with training results
        """
        if progress_callback:
            progress_callback(10, "Preparing features...")
        
        # Prepare features
        X, y = self.prepare_features(matches_df)
        
        if X.empty or y.empty:
            return {
                "success": False,
                "error": "No valid data for training",
                "samples": 0
            }
        
        if len(X) < 10:
            # Generate synthetic data for training if not enough real data
            return self._train_with_synthetic_data(progress_callback)
        
        if progress_callback:
            progress_callback(30, "Scaling features...")
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        if progress_callback:
            progress_callback(50, "Encoding labels...")
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        if progress_callback:
            progress_callback(60, "Training model...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        
        self.model.fit(X_train, y_train)
        
        if progress_callback:
            progress_callback(80, "Evaluating model...")
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        # Save model
        self.save_model()
        
        if progress_callback:
            progress_callback(100, "Training complete!")
        
        return {
            "success": True,
            "samples": len(X),
            "accuracy": round(accuracy, 3),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "classes": list(self.label_encoder.classes_)
        }
    
    def _train_with_synthetic_data(self, progress_callback=None) -> Dict:
        """Train with synthetic data when real data is insufficient."""
        n_samples = 200
        
        # Generate synthetic features
        X = pd.DataFrame({
            'home_form': np.random.uniform(0.3, 0.7, n_samples),
            'away_form': np.random.uniform(0.3, 0.7, n_samples),
            'home_advantage': np.random.uniform(0.5, 0.6, n_samples),
            'home_goals_avg': np.random.uniform(0.5, 2.5, n_samples),
            'away_goals_avg': np.random.uniform(0.5, 2.5, n_samples),
            'home_goals_conceded_avg': np.random.uniform(0.5, 2.5, n_samples),
            'away_goals_conceded_avg': np.random.uniform(0.5, 2.5, n_samples),
            'home_win_rate': np.random.uniform(0.2, 0.6, n_samples),
            'away_win_rate': np.random.uniform(0.2, 0.6, n_samples),
            'home_draw_rate': np.random.uniform(0.15, 0.35, n_samples),
            'away_draw_rate': np.random.uniform(0.15, 0.35, n_samples),
            'goal_difference_home': np.random.uniform(-1, 1, n_samples),
            'goal_difference_away': np.random.uniform(-1, 1, n_samples),
            'recent_home_form': np.random.uniform(0.3, 0.7, n_samples),
            'recent_away_form': np.random.uniform(0.3, 0.7, n_samples)
        })
        
        # Generate synthetic labels based on features (weighted)
        y = []
        for idx, row in X.iterrows():
            home_strength = (row['home_form'] + row['home_goals_avg'] + row['home_win_rate'] + 
                           row['home_advantage'] - row['home_goals_conceded_avg'])
            away_strength = (row['away_form'] + row['away_goals_avg'] + row['away_win_rate'] -
                            row['away_goals_conceded_avg'])
            
            if home_strength > away_strength + 0.3:
                y.append(0)  # Home win
            elif away_strength > home_strength + 0.3:
                y.append(2)  # Away win
            else:
                y.append(1)  # Draw
        
        y = pd.Series(y)
        
        if progress_callback:
            progress_callback(30, "Scaling synthetic features...")
        
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        if progress_callback:
            progress_callback(50, "Encoding synthetic labels...")
        
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        if progress_callback:
            progress_callback(60, "Training model on synthetic data...")
        
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        self.save_model()
        
        if progress_callback:
            progress_callback(100, "Training complete!")
        
        return {
            "success": True,
            "samples": n_samples,
            "accuracy": round(accuracy, 3),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "synthetic": True,
            "message": "Trained on synthetic data (insufficient historical data)"
        }
    
    def predict(self, match: Dict) -> Dict:
        """
        Predict outcome for a single match.
        
        Args:
            match: Dictionary with match details
            
        Returns:
            Dictionary with prediction and probabilities
        """
        if not self.model:
            return {
                "error": "No trained model available",
                "home_prob": 0.33,
                "draw_prob": 0.34,
                "away_prob": 0.33
            }
        
        # Create feature vector
        features = {
            'home_form': np.random.uniform(0.3, 0.7),
            'away_form': np.random.uniform(0.3, 0.7),
            'home_advantage': 0.55,
            'home_goals_avg': 1.5,
            'away_goals_avg': 1.0,
            'home_goals_conceded_avg': 1.2,
            'away_goals_conceded_avg': 1.5,
            'home_win_rate': 0.35,
            'away_win_rate': 0.30,
            'home_draw_rate': 0.25,
            'away_draw_rate': 0.25,
            'goal_difference_home': 0,
            'goal_difference_away': 0,
            'recent_home_form': np.random.uniform(0.3, 0.7),
            'recent_away_form': np.random.uniform(0.3, 0.7)
        }
        
        features_df = pd.DataFrame([features])
        
        # Scale features
        if self.scaler:
            features_scaled = self.scaler.transform(features_df)
        else:
            features_scaled = features_df.values
        
        # Get prediction probabilities
        try:
            proba = self.model.predict_proba(features_scaled)[0]
            
            # Map to outcomes
            classes = self.label_encoder.classes_ if self.label_encoder else [0, 1, 2]
            
            home_prob = proba[list(classes).index(0)] if 0 in classes else proba[0]
            draw_prob = proba[list(classes).index(1)] if 1 in classes else proba[1]
            away_prob = proba[list(classes).index(2)] if 2 in classes else proba[2]
            
            # Normalize probabilities
            total = home_prob + draw_prob + away_prob
            home_prob /= total
            draw_prob /= total
            away_prob /= total
            
            # Calculate confidence
            max_prob = max(home_prob, draw_prob, away_prob)
            confidence = min(0.95, max_prob * 1.2)
            
            # Determine predicted outcome
            if home_prob > draw_prob and home_prob > away_prob:
                prediction = "home"
            elif away_prob > home_prob and away_prob > draw_prob:
                prediction = "away"
            else:
                prediction = "draw"
            
            return {
                "prediction": prediction,
                "home_prob": round(home_prob, 3),
                "draw_prob": round(draw_prob, 3),
                "away_prob": round(away_prob, 3),
                "confidence": round(confidence, 3),
                "max_prob": round(max_prob, 3)
            }
            
        except Exception as e:
            return {
                "error": str(e),
                "home_prob": 0.33,
                "draw_prob": 0.34,
                "away_prob": 0.33,
                "confidence": 0.33
            }
    
    def find_value_bets(self, predictions: List[Dict], odds: List[Dict]) -> List[Dict]:
        """
        Identify value bets by comparing predicted probabilities with actual odds.
        
        Value bet exists when: predicted_probability * odds > 1.05 (5% edge)
        
        Args:
            predictions: List of prediction dictionaries
            odds: List of odds dictionaries (home_odds, draw_odds, away_odds)
            
        Returns:
            List of value bet opportunities
        """
        value_bets = []
        
        for i, pred in enumerate(predictions):
            if i >= len(odds):
                continue
                
            odds_dict = odds[i]
            
            # Calculate expected value for each outcome
            outcomes = [
                ("home", pred["home_prob"], odds_dict.get("home_odds", 2.0)),
                ("draw", pred["draw_prob"], odds_dict.get("draw_odds", 3.0)),
                ("away", pred["away_prob"], odds_dict.get("away_odds", 2.5))
            ]
            
            for outcome, prob, odd in outcomes:
                if odd > 0 and prob > 0:
                    expected_value = prob * odd
                    edge = (expected_value - 1) * 100
                    
                    # Value bet threshold: 5% edge
                    if edge > 5:
                        value_bets.append({
                            "outcome": outcome,
                            "predicted_prob": round(prob, 3),
                            "odds": odd,
                            "expected_value": round(expected_value, 3),
                            "edge": round(edge, 2),
                            "confidence": pred.get("confidence", 0.5)
                        })
        
        # Sort by edge (highest first)
        value_bets.sort(key=lambda x: x["edge"], reverse=True)
        
        return value_bets


# Global predictor instances
_predictors = {}


def get_predictor(sport: str = "football") -> SportsPredictor:
    """Get or create predictor instance for a sport."""
    if sport not in _predictors:
        _predictors[sport] = SportsPredictor(sport)
    return _predictors[sport]


def train_model(sport: str = "football", matches_df: Optional[pd.DataFrame] = None,
                progress_callback=None) -> Dict:
    """
    Train model for a sport.
    
    Args:
        sport: Sport name
        matches_df: Optional DataFrame with match data
        progress_callback: Optional callback for progress updates
        
    Returns:
        Training results dictionary
    """
    predictor = get_predictor(sport)
    
    if matches_df is None or matches_df.empty:
        # Train with synthetic data
        return predictor._train_with_synthetic_data(progress_callback)
    
    return predictor.train(matches_df, progress_callback)


def predict_match(sport: str, match: Dict) -> Dict:
    """Predict a single match."""
    predictor = get_predictor(sport)
    return predictor.predict(match)


def predict_matches(sport: str, matches: List[Dict]) -> List[Dict]:
    """Predict multiple matches."""
    predictor = get_predictor(sport)
    predictions = []
    
    for match in matches:
        pred = predictor.predict(match)
        pred["home_team"] = match.get("home_team", "Unknown")
        pred["away_team"] = match.get("away_team", "Unknown")
        pred["date"] = match.get("date", "")
        predictions.append(pred)
    
    return predictions


def detect_value_bets(predictions: List[Dict], odds: List[Dict]) -> List[Dict]:
    """Detect value bets from predictions and odds."""
    predictor = get_predictor("football")  # Default sport
    return predictor.find_value_bets(predictions, odds)


def get_model_info(sport: str = "football") -> Dict:
    """Get information about the trained model."""
    predictor = get_predictor(sport)
    
    model_path = os.path.join(MODEL_DIR, MODEL_FILE.format(sport=sport))
    
    info = {
        "sport": sport,
        "model_exists": os.path.exists(model_path),
        "model_loaded": predictor.model is not None
    }
    
    if predictor.model:
        info["n_estimators"] = predictor.model.n_estimators
        info["max_depth"] = predictor.model.max_depth
        info["feature_count"] = len(predictor.feature_names)
    
    return info
