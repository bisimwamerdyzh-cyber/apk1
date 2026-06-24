"""
Data Fetcher Module - Sports Prediction App
============================================
Fetches real sports data from free public sources without API keys.
Sources: OpenLigaDB, TheSportsDB (public endpoints)

NO API KEYS REQUIRED - All endpoints are public/free.
"""

import requests
import hashlib
import sqlite3
import json
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple
import pandas as pd
import time
import random

# Configuration
DATABASE_PATH = "sports_data.db"
BASE_URLS = {
    "openligadb": "https://api.openligadb.de/v1",
    "thesportsdb": "https://www.thesportsdb.com/api/v1/json/3"
}

# User-Agent rotation for respectful scraping
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 15_0 like Mac OS X) AppleWebKit/605.1.15",
]

def get_user_agent() -> str:
    """Return a random user agent for requests."""
    return random.choice(USER_AGENTS)

def get_db_connection() -> sqlite3.Connection:
    """Create and return a database connection."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_database():
    """Initialize the SQLite database with required tables."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Matches table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS matches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_hash TEXT UNIQUE NOT NULL,
            sport TEXT NOT NULL,
            date TEXT NOT NULL,
            home_team TEXT NOT NULL,
            away_team TEXT NOT NULL,
            home_score INTEGER,
            away_score INTEGER,
            status TEXT DEFAULT 'scheduled',
            home_odds REAL,
            draw_odds REAL,
            away_odds REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Team stats table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS team_stats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sport TEXT NOT NULL,
            team_name TEXT NOT NULL,
            matches_played INTEGER DEFAULT 0,
            wins INTEGER DEFAULT 0,
            draws INTEGER DEFAULT 0,
            losses INTEGER DEFAULT 0,
            goals_for INTEGER DEFAULT 0,
            goals_against INTEGER DEFAULT 0,
            home_wins INTEGER DEFAULT 0,
            home_draws INTEGER DEFAULT 0,
            home_losses INTEGER DEFAULT 0,
            away_wins INTEGER DEFAULT 0,
            away_draws INTEGER DEFAULT 0,
            away_losses INTEGER DEFAULT 0,
            last_updated TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(sport, team_name)
        )
    """)
    
    # Training log table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS training_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sport TEXT NOT NULL,
            model_version INTEGER DEFAULT 1,
            training_date TEXT NOT NULL,
            samples_count INTEGER,
            accuracy REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    conn.commit()
    conn.close()

def generate_match_hash(sport: str, date: str, home: str, away: str) -> str:
    """Generate a unique hash for a match."""
    data = f"{sport}|{date}|{home}|{away}"
    return hashlib.md5(data.encode()).hexdigest()

def make_request(url: str, params: Optional[Dict] = None, retries: int = 3) -> Optional[Dict]:
    """Make a GET request with retry logic and exponential backoff."""
    headers = {"User-Agent": get_user_agent()}
    
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=15)
            
            # Handle rate limiting
            if response.status_code == 429:
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                time.sleep(wait_time)
                continue
            
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.RequestException as e:
            if attempt == retries - 1:
                print(f"Request failed after {retries} attempts: {e}")
                return None
            wait_time = (2 ** attempt) + random.uniform(0, 1)
            time.sleep(wait_time)
    
    return None

# ==================== OpenLigaDB Functions ====================

def fetch_openligadb_fixtures(sport: str = "football", days: int = 7) -> List[Dict]:
    """
    Fetch upcoming fixtures from OpenLigaDB.
    
    Sport codes:
    - football: Bundesliga, Champions League, etc.
    - basketball: BBL, EuroLeague
    - handball: Handball-Bundesliga
    """
    fixtures = []
    
    # Get leagues for the sport
    leagues_url = f"{BASE_URLS['openligadb']}/leagues"
    leagues_data = make_request(leagues_url)
    
    if not leagues_data or "leagues" not in leagues_data:
        print("Failed to fetch leagues from OpenLigaDB")
        return fixtures
    
    # Filter leagues by sport (case-insensitive)
    sport_lower = sport.lower()
    target_leagues = []
    
    for league in leagues_data["leagues"]:
        league_name = league.get("name", "").lower()
        if sport_lower in league_name or league.get("sport") == sport:
            target_leagues.append(league)
    
    # If no specific sport match, use popular football leagues
    if not target_leagues:
        popular_ids = [1, 2, 3, 4, 5]  # Bundesliga, etc.
        target_leagues = [{"id": lid, "name": f"League {lid}"} for lid in popular_ids]
    
    # Fetch fixtures for each league
    for league in target_leagues[:5]:  # Limit to 5 leagues
        league_id = league.get("id")
        if not league_id:
            continue
            
        fixtures_url = f"{BASE_URLS['openligadb']}/fixtures"
        params = {"leagueId": league_id, "all": "true"}
        fixtures_data = make_request(fixtures_url, params)
        
        if fixtures_data and "fixtures" in fixtures_data:
            for fixture in fixtures_data["fixtures"][:20]:  # Limit per league
                fixtures.append({
                    "sport": sport,
                    "date": fixture.get("date"),
                    "home_team": fixture.get("homeTeam", {}).get("name", "Unknown"),
                    "away_team": fixture.get("awayTeam", {}).get("name", "Unknown"),
                    "home_score": fixture.get("homeGoals"),
                    "away_score": fixture.get("awayGoals"),
                    "status": "finished" if fixture.get("status") == "finished" else "scheduled",
                    "league": league.get("name")
                })
    
    return fixtures

def fetch_openligadb_historical(sport: str = "football", seasons: int = 2) -> pd.DataFrame:
    """Fetch historical match data from OpenLigaDB."""
    all_matches = []
    
    # Get leagues
    leagues_data = make_request(f"{BASE_URLS['openligadb']}/leagues")
    
    if not leagues_data or "leagues" not in leagues_data:
        return pd.DataFrame()
    
    # Get fixtures for multiple leagues
    for league in leagues_data["leagues"][:10]:  # Top 10 leagues
        league_id = league.get("id")
        if not league_id:
            continue
            
        fixtures_data = make_request(
            f"{BASE_URLS['openligadb']}/fixtures",
            {"leagueId": league_id, "all": "true"}
        )
        
        if fixtures_data and "fixtures" in fixtures_data:
            for fixture in fixtures_data["fixtures"]:
                # Only include finished matches
                if fixture.get("status") == "finished":
                    all_matches.append({
                        "sport": sport,
                        "date": fixture.get("date"),
                        "home_team": fixture.get("homeTeam", {}).get("name", "Unknown"),
                        "away_team": fixture.get("awayTeam", {}).get("name", "Unknown"),
                        "home_score": fixture.get("homeGoals", 0),
                        "away_score": fixture.get("awayGoals", 0),
                        "status": "finished"
                    })
    
    return pd.DataFrame(all_matches)

# ==================== TheSportsDB Functions ====================

def fetch_thesportsdb_events(sport: str = "football") -> List[Dict]:
    """Fetch events from TheSportsDB (public API)."""
    events = []
    
    # Get upcoming events (next 7 days)
    tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    url = f"{BASE_URLS['thesportsdb']}/searchevent.php"
    params = {"date": tomorrow}
    
    data = make_request(url, params)
    
    if data and "events" in data:
        for event in data["events"][:30]:  # Limit results
            events.append({
                "sport": sport,
                "date": event.get("dateEvent"),
                "home_team": event.get("strHomeTeam", "Unknown"),
                "away_team": event.get("strAwayTeam", "Unknown"),
                "home_score": event.get("intHomeScore"),
                "away_score": event.get("intAwayScore"),
                "status": "scheduled",
                "league": event.get("strLeague")
            })
    
    return events

def fetch_thesportsdb_past_events(sport: str = "football", days: int = 365) -> List[Dict]:
    """Fetch past events from TheSportsDB."""
    all_events = []
    
    # Fetch events from the past year (sample dates)
    for i in range(0, days, 30):  # Every 30 days
        past_date = (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d")
        url = f"{BASE_URLS['thesportsdb']}/searchevent.php"
        params = {"date": past_date}
        
        data = make_request(url, params)
        
        if data and "events" in data:
            for event in data["events"][:10]:
                home_score = event.get("intHomeScore")
                away_score = event.get("intAwayScore")
                
                # Only include completed matches
                if home_score is not None and away_score is not None:
                    all_events.append({
                        "sport": sport,
                        "date": event.get("dateEvent"),
                        "home_team": event.get("strHomeTeam", "Unknown"),
                        "away_team": event.get("strAwayTeam", "Unknown"),
                        "home_score": int(home_score),
                        "away_score": int(away_score),
                        "status": "finished"
                    })
    
    return all_events

# ==================== Odds Estimation ====================

def estimate_odds(home_team: str, away_team: str, sport: str) -> Tuple[float, float, float]:
    """
    Estimate odds based on team statistics from database.
    Returns (home_odds, draw_odds, away_odds)
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Get team stats
    cursor.execute("""
        SELECT * FROM team_stats 
        WHERE sport = ? AND team_name = ?
    """, (sport, home_team))
    home_stats = cursor.fetchone()
    
    cursor.execute("""
        SELECT * FROM team_stats 
        WHERE sport = ? AND team_name = ?
    """, (sport, away_team))
    away_stats = cursor.fetchone()
    
    conn.close()
    
    # Base probabilities
    home_prob = 0.40
    draw_prob = 0.25
    away_prob = 0.35
    
    # Adjust based on stats if available
    if home_stats and away_stats:
        home_wins = home_stats["wins"]
        home_matches = max(home_stats["matches_played"], 1)
        away_wins = away_stats["wins"]
        away_matches = max(away_stats["matches_played"], 1)
        
        home_win_rate = home_wins / home_matches
        away_win_rate = away_wins / away_matches
        
        # Adjust probabilities
        if home_win_rate > away_win_rate:
            home_prob += 0.15
            away_prob -= 0.10
            draw_prob -= 0.05
        elif away_win_rate > home_win_rate:
            away_prob += 0.15
            home_prob -= 0.10
            draw_prob -= 0.05
        
        # Normalize
        total = home_prob + draw_prob + away_prob
        home_prob /= total
        draw_prob /= total
        away_prob /= total
    
    # Convert to odds (with bookmaker margin)
    margin = 1.05
    home_odds = margin / home_prob if home_prob > 0 else 10.0
    draw_odds = margin / draw_prob if draw_prob > 0 else 10.0
    away_odds = margin / away_prob if away_prob > 0 else 10.0
    
    return round(home_odds, 2), round(draw_odds, 2), round(away_odds, 2)

# ==================== Database Operations ====================

def save_matches(matches: List[Dict], sport: str):
    """Save matches to database with deduplication."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    saved_count = 0
    
    for match in matches:
        match_hash = generate_match_hash(
            sport,
            match.get("date", ""),
            match.get("home_team", ""),
            match.get("away_team", "")
        )
        
        # Check if match exists
        cursor.execute("""
            SELECT id FROM matches WHERE match_hash = ?
        """, (match_hash,))
        
        if cursor.fetchone():
            # Update existing match
            cursor.execute("""
                UPDATE matches SET
                    home_score = COALESCE(?, home_score),
                    away_score = COALESCE(?, away_score),
                    status = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE match_hash = ?
            """, (
                match.get("home_score"),
                match.get("away_score"),
                match.get("status", "scheduled"),
                match_hash
            ))
        else:
            # Insert new match
            cursor.execute("""
                INSERT INTO matches (
                    match_hash, sport, date, home_team, away_team,
                    home_score, away_score, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                match_hash,
                sport,
                match.get("date", ""),
                match.get("home_team", ""),
                match.get("away_team", ""),
                match.get("home_score"),
                match.get("away_score"),
                match.get("status", "scheduled")
            ))
        
        saved_count += 1
    
    conn.commit()
    conn.close()
    return saved_count

def update_team_stats(sport: str):
    """Update team statistics from match history."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Get all finished matches for the sport
    cursor.execute("""
        SELECT home_team, away_team, home_score, away_score
        FROM matches
        WHERE sport = ? AND status = 'finished'
    """, (sport,))
    
    matches = cursor.fetchall()
    
    # Calculate stats for each team
    team_data = {}
    
    for match in matches:
        home_team = match["home_team"]
        away_team = match["away_team"]
        home_score = match["home_score"] or 0
        away_score = match["away_score"] or 0
        
        # Initialize team data if needed
        for team in [home_team, away_team]:
            if team not in team_data:
                team_data[team] = {
                    "matches_played": 0, "wins": 0, "draws": 0, "losses": 0,
                    "goals_for": 0, "goals_against": 0,
                    "home_wins": 0, "home_draws": 0, "home_losses": 0,
                    "away_wins": 0, "away_draws": 0, "away_losses": 0
                }
        
        # Update home team stats
        team_data[home_team]["matches_played"] += 1
        team_data[home_team]["goals_for"] += home_score
        team_data[home_team]["goals_against"] += away_score
        
        if home_score > away_score:
            team_data[home_team]["wins"] += 1
            team_data[home_team]["home_wins"] += 1
            team_data[away_team]["losses"] += 1
            team_data[away_team]["away_losses"] += 1
        elif home_score < away_score:
            team_data[home_team]["losses"] += 1
            team_data[home_team]["home_losses"] += 1
            team_data[away_team]["wins"] += 1
            team_data[away_team]["away_wins"] += 1
        else:
            team_data[home_team]["draws"] += 1
            team_data[home_team]["home_draws"] += 1
            team_data[away_team]["draws"] += 1
            team_data[away_team]["away_draws"] += 1
        
        # Update away team stats
        team_data[away_team]["matches_played"] += 1
        team_data[away_team]["goals_for"] += away_score
        team_data[away_team]["goals_against"] += home_score
    
    # Save to database
    for team, stats in team_data.items():
        cursor.execute("""
            INSERT OR REPLACE INTO team_stats (
                sport, team_name, matches_played, wins, draws, losses,
                goals_for, goals_against, home_wins, home_draws, home_losses,
                away_wins, away_draws, away_losses, last_updated
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        """, (
            sport, team, stats["matches_played"], stats["wins"], stats["draws"],
            stats["losses"], stats["goals_for"], stats["goals_against"],
            stats["home_wins"], stats["home_draws"], stats["home_losses"],
            stats["away_wins"], stats["away_draws"], stats["away_losses"]
        ))
    
    conn.commit()
    conn.close()

def get_historical_matches(sport: str, limit: int = 500) -> pd.DataFrame:
    """Get historical matches from database."""
    conn = get_db_connection()
    
    query = """
        SELECT date, home_team, away_team, home_score, away_score
        FROM matches
        WHERE sport = ? AND status = 'finished'
        ORDER BY date DESC
        LIMIT ?
    """
    
    df = pd.read_sql_query(query, conn, params=(sport, limit))
    conn.close()
    
    return df

def get_upcoming_matches(sport: str, days: int = 7) -> List[Dict]:
    """Get upcoming matches from database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    today = datetime.now().date()
    future_date = (today + timedelta(days=days)).isoformat()
    
    cursor.execute("""
        SELECT date, home_team, away_team, home_score, away_score, status
        FROM matches
        WHERE sport = ? AND status != 'finished'
        AND date >= ?
        ORDER BY date ASC
        LIMIT 50
    """, (sport, today.isoformat()))
    
    matches = [dict(row) for row in cursor.fetchall()]
    conn.close()
    
    return matches

# ==================== Main Fetch Functions ====================

def fetch_all_data(sport: str = "football") -> Dict:
    """
    Fetch all available data from multiple sources.
    Returns a dictionary with fixtures, historical data, and status.
    """
    result = {
        "sport": sport,
        "fixtures": [],
        "historical": [],
        "sources": [],
        "errors": []
    }
    
    # Fetch from OpenLigaDB
    try:
        ol_fixtures = fetch_openligadb_fixtures(sport)
        if ol_fixtures:
            result["fixtures"].extend(ol_fixtures)
            result["sources"].append("OpenLigaDB")
    except Exception as e:
        result["errors"].append(f"OpenLigaDB: {str(e)}")
    
    # Fetch from TheSportsDB
    try:
        ts_fixtures = fetch_thesportsdb_events(sport)
        if ts_fixtures:
            result["fixtures"].extend(ts_fixtures)
            if "TheSportsDB" not in result["sources"]:
                result["sources"].append("TheSportsDB")
    except Exception as e:
        result["errors"].append(f"TheSportsDB: {str(e)}")
    
    # Fetch historical data
    try:
        ol_historical = fetch_openligadb_historical(sport)
        if not ol_historical.empty:
            result["historical"] = ol_historical.to_dict('records')
    except Exception as e:
        result["errors"].append(f"Historical fetch: {str(e)}")
    
    # Save to database
    if result["fixtures"]:
        save_matches(result["fixtures"], sport)
    
    # Update team stats
    update_team_stats(sport)
    
    return result

def refresh_data(sport: str = "football") -> Dict:
    """
    Refresh all data for a sport.
    Returns status and counts.
    """
    result = fetch_all_data(sport)
    
    return {
        "status": "success" if not result["errors"] else "partial",
        "fixtures_count": len(result["fixtures"]),
        "historical_count": len(result["historical"]),
        "sources": result["sources"],
        "errors": result["errors"]
    }

# Initialize database on module load
init_database()
