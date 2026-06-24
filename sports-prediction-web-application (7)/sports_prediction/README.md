# 🏆 Sports Predictor - Application de Prédictions Sportives

Application web complète de prédiction sportive utilisant **Random Forest** et des données réelles sans aucune clé API.

## 🎯 Fonctionnalités

- ⚽ **Plusieurs sports**: Football, Basketball, Tennis, Handball
- 🤖 **Machine Learning**: Modèle Random Forest pour les prédictions
- 📊 **Données réelles**: Scraping depuis OpenLigaDB et TheSportsDB
- 💰 **Value Bets**: Détection automatique des paris à valeur positive
- 📱 **Interface moderne**: Design responsive et animations fluides
- 💯 **100% Gratuit**: Aucune clé API requise

## 📋 Prérequis

- Python 3.9 ou supérieur
- pip (gestionnaire de paquets Python)

## 🚀 Installation & Lancement

### 1. Créer un environnement virtuel

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 3. Lancer l'application

```bash
python app.py
```

L'application sera disponible à l'adresse: **http://localhost:5000**

## 📁 Structure du projet

```
sports_prediction/
├── app.py              # Serveur Flask principal
├── data_fetcher.py     # Module de récupération de données
├── predictor.py        # Modèle Random Forest et prédictions
├── requirements.txt    # Dépendances Python
├── templates/
│   └── index.html      # Interface utilisateur
├── static/
│   ├── style.css       # Styles CSS
│   └── script.js       # JavaScript frontend
├── models/             # Modèles entraînés (généré)
└── sports_data.db      # Base de données SQLite (généré)
```

## 🔌 API Endpoints

| Endpoint | Méthode | Description |
|----------|---------|-------------|
| `/` | GET | Page principale |
| `/api/health` | GET | Vérification de santé |
| `/api/sports` | GET | Liste des sports disponibles |
| `/api/fixtures` | GET | Matchs à venir |
| `/api/predict` | GET | Obtenir les prédictions |
| `/api/retrain` | GET | Ré-entraîner le modèle |
| `/api/refresh` | GET | Actualiser les données |
| `/api/model-info` | GET | Informations du modèle |
| `/api/stats` | GET | Statistiques du sport |

##  Comment fonctionne le modèle

### Features utilisées
1. **Forme récente** - Performance des équipes sur les derniers matchs
2. **Avantage terrain** - Bonus pour l'équipe à domicile
3. **Moyenne de buts** - Buts marqués/concédés en moyenne
4. **Taux de victoires** - Pourcentage de victoires domicile/extérieur
5. **Différence de buts** - Écart entre buts marqués et encaissés

### Détection de Value Bets

Un **Value Bet** est identifié lorsque:
```
Probabilité prédite × Cote > 1.05 (edge > 5%)
```

Exemple: Si le modèle prédit 60% de chance de victoire et la cote est 2.2:
- Valeur attendue: 0.60 × 2.2 = 1.32
- Edge: (1.32 - 1) × 100 = **32%** ✅ Value Bet!

## 📊 Sources de données

- **OpenLigaDB**: Données de matchs (football, basketball, handball)
- **TheSportsDB**: Événements sportifs et résultats
- **Estimation de cotes**: Algorithmes basés sur les statistiques d'équipes

## ⚠️ Avertissement

> Les paris sportifs comportent des risques financiers importants. Ce modèle prédictif n'offre **aucune garantie de succès**. Utilisez-le uniquement à titre informatif. Les performances passées ne préjugent pas des résultats futurs.

## 🔧 Dépannage

### Problème: "No module named 'flask'"
```bash
pip install -r requirements.txt
```

### Problème: Port 5000 déjà utilisé
Modifiez le port dans `app.py`:
```python
app.run(host='0.0.0.0', port=8080, debug=True)
```

### Problème: Aucune donnée récupérée
Le modèle utilise des données synthétiques si les sources sont indisponibles.

## 📝 Licence

Ce projet est fourni à titre éducatif. L'auteur décline toute responsabilité concernant les pertes financières résultant de l'utilisation de cette application.

## 🙏 Crédits

- **Machine Learning**: scikit-learn (Random Forest)
- **Web Framework**: Flask
- **Données**: OpenLigaDB, TheSportsDB
- **Design**: Interface moderne avec CSS pur
