"""
Sports Prediction App - Flask Backend
======================================
Complete sports prediction application with Random Forest ML.

NO API KEYS REQUIRED - All data from free public sources.

Installation & Setup:
---------------------
1. Create virtual environment:
   python3 -m venv venv

2. Activate virtual environment:
   On Windows: venv\\Scripts\\activate
   On Linux/Mac: source venv/bin/activate

3. Install dependencies:
   pip install -r requirements.txt

4. (Optional) For Playwright scraping:
   playwright install chromium

5. Run the application:
   python app.py

The app will start at http://localhost:5000

⚠️ DISCLAIMER:
Sports betting involves significant financial risk. This predictive model
offers no guarantee of success. Use for informational purposes only.
Past performance does not indicate future results.
"""

from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import json
import os
from datetime import datetime, timedelta
import pandas as pd
from typing import Dict, List, Optional

# Import custom modules
from data_fetcher import (
    init_database, refresh_data, get_historical_matches,
    get_upcoming_matches, estimate_odds, save_matches
)
from predictor import (
    get_predictor, train_model, predict_matches, detect_value_bets,
    get_model_info
)

# Initialize Flask app
app = Flask(__name__, 
            template_folder='templates',
            static_folder='static')
CORS(app)

# Configuration
app.config['JSON_SORT_KEYS'] = False

# Initialize database on startup
init_database()


@app.route('/')
def index():
    """Serve the main HTML page."""
    return render_template('index.html')


@app.route('/api/health')
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    })


@app.route('/api/sports')
def get_sports():
    """Get available sports."""
    sports = [
        {"id": "football", "name": "⚽ Football", "description": "Soccer matches worldwide"},
        {"id": "basketball", "name": "🏀 Basketball", "description": "NBA, EuroLeague and more"},
        {"id": "tennis", "name": "🎾 Tennis", "description": "ATP, WTA tournaments"},
        {"id": "handball", "name": "🤾 Handball", "description": "European handball leagues"}
    ]
    return jsonify(sports)


@app.route('/api/fixtures')
def get_fixtures():
    """Get upcoming fixtures for a sport."""
    sport = request.args.get('sport', 'football')
    days = int(request.args.get('days', 7))
    
    try:
        # Get fixtures from database
        matches = get_upcoming_matches(sport, days)
        
        # Add estimated odds for each match
        for match in matches:
            home_odds, draw_odds, away_odds = estimate_odds(
                match.get('home_team', ''),
                match.get('away_team', ''),
                sport
            )
            match['home_odds'] = home_odds
            match['draw_odds'] = draw_odds
            match['away_odds'] = away_odds
        
        return jsonify({
            "success": True,
            "sport": sport,
            "count": len(matches),
            "fixtures": matches
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "fixtures": []
        }), 500


@app.route('/api/predict')
def predict():
    """
    Get predictions for upcoming matches.
    
    Query parameters:
        - sport: Sport name (default: football)
        - days: Number of days ahead (default: 7)
    """
    sport = request.args.get('sport', 'football')
    days = int(request.args.get('days', 7))
    
    try:
        # Get upcoming matches
        matches = get_upcoming_matches(sport, days)
        
        if not matches:
            # Generate some sample matches if none available
            matches = generate_sample_matches(sport)
        
        # Get predictor and check if model exists
        predictor = get_predictor(sport)
        model_info = get_model_info(sport)
        
        # If no model, train one first
        if not model_info.get('model_loaded'):
            historical = get_historical_matches(sport, 500)
            train_result = train_model(sport, historical)
            if not train_result.get('success'):
                # Train with synthetic data
                train_result = train_model(sport, pd.DataFrame())
        
        # Get predictions for all matches
        predictions = predict_matches(sport, matches)
        
        # Add odds to each prediction
        for i, pred in enumerate(predictions):
            match = matches[i] if i < len(matches) else {}
            home_odds, draw_odds, away_odds = estimate_odds(
                match.get('home_team', ''),
                match.get('away_team', ''),
                sport
            )
            pred['home_odds'] = home_odds
            pred['draw_odds'] = draw_odds
            pred['away_odds'] = away_odds
            
            # Check for value bets
            value_bets = detect_value_bets(
                [pred],
                [{'home_odds': home_odds, 'draw_odds': draw_odds, 'away_odds': away_odds}]
            )
            pred['value_bets'] = value_bets
            pred['has_value_bet'] = len(value_bets) > 0
            if pred['has_value_bet']:
                pred['best_value_bet'] = value_bets[0]
        
        return jsonify({
            "success": True,
            "sport": sport,
            "count": len(predictions),
            "predictions": predictions,
            "model_loaded": model_info.get('model_loaded', False)
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "predictions": []
        }), 500


@app.route('/api/retrain', methods=['GET', 'POST'])
def retrain():
    """
    Retrain the model for a sport.
    
    Query parameters:
        - sport: Sport name (default: football)
    
    Returns training progress and results.
    """
    sport = request.args.get('sport', 'football')
    
    try:
        # Get historical data
        historical = get_historical_matches(sport, 1000)
        
        # Define progress callback
        progress_data = {"progress": 0, "status": "starting"}
        
        def progress_callback(progress: int, status: str):
            progress_data["progress"] = progress
            progress_data["status"] = status
        
        # Train the model
        if not historical.empty:
            result = train_model(sport, historical, progress_callback)
        else:
            result = train_model(sport, pd.DataFrame(), progress_callback)
        
        return jsonify({
            "success": result.get('success', False),
            "sport": sport,
            "progress": progress_data["progress"],
            "status": progress_data["status"],
            "samples": result.get('samples', 0),
            "accuracy": result.get('accuracy', 0),
            "message": result.get('message', 'Model trained successfully')
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "progress": 0,
            "status": "error"
        }), 500


@app.route('/api/refresh')
def refresh():
    """
    Refresh data from external sources.
    
    Query parameters:
        - sport: Sport name (default: football)
    """
    sport = request.args.get('sport', 'football')
    
    try:
        result = refresh_data(sport)
        
        return jsonify({
            "success": True,
            "status": result.get('status', 'unknown'),
            "fixtures_count": result.get('fixtures_count', 0),
            "historical_count": result.get('historical_count', 0),
            "sources": result.get('sources', []),
            "errors": result.get('errors', [])
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/model-info')
def api_model_info():
    """Get information about the trained model."""
    sport = request.args.get('sport', 'football')
    
    info = get_model_info(sport)
    
    # Add database stats
    try:
        historical = get_historical_matches(sport, 1)
        info['historical_matches'] = len(historical)
    except:
        info['historical_matches'] = 0
    
    return jsonify(info)


@app.route('/api/stats')
def get_stats():
    """Get statistics for a sport."""
    sport = request.args.get('sport', 'football')
    
    try:
        historical = get_historical_matches(sport, 1000)
        
        if historical.empty:
            return jsonify({
                "success": True,
                "stats": {
                    "total_matches": 0,
                    "home_wins": 0,
                    "draws": 0,
                    "away_wins": 0
                }
            })
        
        # Calculate statistics
        home_wins = (historical['home_score'] > historical['away_score']).sum()
        draws = (historical['home_score'] == historical['away_score']).sum()
        away_wins = (historical['home_score'] < historical['away_score']).sum()
        total = len(historical)
        
        return jsonify({
            "success": True,
            "stats": {
                "total_matches": int(total),
                "home_wins": int(home_wins),
                "draws": int(draws),
                "away_wins": int(away_wins),
                "home_win_rate": round(home_wins / total * 100, 1) if total > 0 else 0,
                "draw_rate": round(draws / total * 100, 1) if total > 0 else 0,
                "away_win_rate": round(away_wins / total * 100, 1) if total > 0 else 0
            }
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


def generate_sample_matches(sport: str, count: int = 5) -> List[Dict]:
    """
    Generate sample matches when no real data is available.
    These are illustrative only, not actual predictions.
    """
    teams = {
        "football": ["Real Madrid", "Barcelona", "Bayern Munich", "Manchester City", 
                     "Liverpool", "Paris Saint-Germain", "Juventus", "AC Milan",
                     "Arsenal", "Chelsea", "Inter Milan", "Atletico Madrid"],
        "basketball": ["Lakers", "Warriors", "Celtics", "Bulls", "Heat", "Nets",
                       "76ers", "Suns", "Mavericks", "Rockets"],
        "tennis": ["Novak Djokovic", "Carlos Alcaraz", "Jannik Sinner", "Daniil Medvedev",
                   "Andrey Rublev", "Stefanos Tsitsipas", "Alexander Zverev", "Holger Rune"],
        "handball": ["THW Kiel", "Barcelona", "Paris Saint-Germain", "Aalborg",
                     "Flensburg", "Veszprém", "Kielce", "Magdeburg"]
    }
    
    sport_teams = teams.get(sport, teams["football"])
    matches = []
    
    for i in range(count):
        home = sport_teams[i % len(sport_teams)]
        away = sport_teams[(i + len(sport_teams) // 2) % len(sport_teams)]
        
        matches.append({
            "date": (datetime.now() + timedelta(days=i+1)).isoformat(),
            "home_team": home,
            "away_team": away,
            "status": "scheduled",
            "sample": True
        })
    
    return matches


# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == '__main__':
    print("=" * 60)
    print("🏆 Sports Prediction App")
    print("=" * 60)
    print("\n📡 Server starting at http://localhost:5000")
    print("\n🔌 Available endpoints:")
    print("   GET  /                    - Main page")
    print("   GET  /api/health          - Health check")
    print("   GET  /api/sports          - Available sports")
    print("   GET  /api/fixtures        - Upcoming fixtures")
    print("   GET  /api/predict         - Get predictions")
    print("   GET  /api/retrain         - Retrain model")
    print("   GET  /api/refresh         - Refresh data")
    print("   GET  /api/model-info      - Model information")
    print("   GET  /api/stats           - Statistics")
    print("\n⚠️  DISCLAIMER:")
    print("   Sports betting involves financial risk. This model offers")
    print("   no guarantee of success. Use for informational purposes only.")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=5000, debug=True)
