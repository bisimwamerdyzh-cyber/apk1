/**
 * Sports Prediction App - Frontend JavaScript
 * ============================================
 * Handles UI interactions, API calls, and data display.
 */

// Configuration
const API_BASE = '';

// State
let currentSport = 'football';
let isLoading = false;
let isTraining = false;

// DOM Elements
const elements = {
    sportSelect: document.getElementById('sport-select'),
    predictBtn: document.getElementById('predict-btn'),
    retrainBtn: document.getElementById('retrain-btn'),
    refreshBtn: document.getElementById('refresh-btn'),
    progressContainer: document.getElementById('progress-container'),
    progressFill: document.getElementById('progress-fill'),
    progressStatus: document.getElementById('progress-status'),
    progressPercent: document.getElementById('progress-percent'),
    predictionsGrid: document.getElementById('predictions-grid'),
    predictionsCount: document.getElementById('predictions-count'),
    loadingState: document.getElementById('loading-state'),
    emptyState: document.getElementById('empty-state'),
    statsSection: document.getElementById('stats-section'),
    statsGrid: document.getElementById('stats-grid'),
    modelInfo: document.getElementById('model-info'),
    toastContainer: document.getElementById('toast-container')
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    initEventListeners();
    loadSports();
});

// Event Listeners
function initEventListeners() {
    elements.sportSelect.addEventListener('change', (e) => {
        currentSport = e.target.value;
        showToast('Sport sélectionné: ' + e.target.options[e.target.selectedIndex].text, 'info');
    });

    elements.predictBtn.addEventListener('click', handlePredict);
    elements.retrainBtn.addEventListener('click', handleRetrain);
    elements.refreshBtn.addEventListener('click', handleRefresh);
}

// API Functions
async function loadSports() {
    try {
        const response = await fetch(`${API_BASE}/api/sports`);
        const data = await response.json();
        console.log('Available sports:', data);
    } catch (error) {
        console.error('Error loading sports:', error);
    }
}

async function handlePredict() {
    if (isLoading) return;

    isLoading = true;
    setLoading(true);

    try {
        const response = await fetch(`${API_BASE}/api/predict?sport=${currentSport}`);
        const data = await response.json();

        if (data.success) {
            displayPredictions(data.predictions);
            updateModelInfo(data.model_loaded);
            showToast(`${data.count} prédictions générées avec succès !`, 'success');
        } else {
            showToast('Erreur: ' + (data.error || 'Impossible de générer les prédictions'), 'error');
        }
    } catch (error) {
        console.error('Prediction error:', error);
        showToast('Erreur de connexion au serveur', 'error');
    } finally {
        isLoading = false;
        setLoading(false);
    }
}

async function handleRetrain() {
    if (isTraining) return;

    isTraining = true;
    elements.retrainBtn.disabled = true;
    showProgress(true);

    try {
        const response = await fetch(`${API_BASE}/api/retrain?sport=${currentSport}`);
        const data = await response.json();

        updateProgress(100, 'Terminé !');

        if (data.success) {
            showToast(`Modèle ré-entraîné avec ${data.samples} échantillons (précision: ${data.accuracy * 100}%)`, 'success');
        } else {
            showToast('Erreur d\'entraînement: ' + (data.error || 'Inconnue'), 'error');
        }
    } catch (error) {
        console.error('Retrain error:', error);
        showToast('Erreur de connexion au serveur', 'error');
    } finally {
        isTraining = false;
        elements.retrainBtn.disabled = false;
        setTimeout(() => showProgress(false), 2000);
    }
}

async function handleRefresh() {
    if (isLoading) return;

    isLoading = true;
    elements.refreshBtn.disabled = true;
    showToast('Actualisation des données...', 'info');

    try {
        const response = await fetch(`${API_BASE}/api/refresh?sport=${currentSport}`);
        const data = await response.json();

        if (data.success) {
            showToast(`Données actualisées: ${data.fixtures_count} matchs, ${data.historical_count} historiques`, 'success');
            
            // Also fetch stats
            await loadStats();
        } else {
            showToast('Erreur d\'actualisation: ' + (data.error || 'Inconnue'), 'error');
        }
    } catch (error) {
        console.error('Refresh error:', error);
        showToast('Erreur de connexion au serveur', 'error');
    } finally {
        isLoading = false;
        elements.refreshBtn.disabled = false;
    }
}

async function loadStats() {
    try {
        const response = await fetch(`${API_BASE}/api/stats?sport=${currentSport}`);
        const data = await response.json();

        if (data.success) {
            displayStats(data.stats);
        }
    } catch (error) {
        console.error('Stats error:', error);
    }
}

async function updateModelInfo(modelLoaded) {
    try {
        const response = await fetch(`${API_BASE}/api/model-info?sport=${currentSport}`);
        const data = await response.json();

        elements.modelInfo.innerHTML = `
            <div class="model-info-item">
                <div class="model-info-label">Modèle entraîné</div>
                <div class="model-info-value">${data.model_loaded ? '✅ Oui' : '❌ Non'}</div>
            </div>
            <div class="model-info-item">
                <div class="model-info-label">Arbres décisionnels</div>
                <div class="model-info-value">${data.n_estimators || 'N/A'}</div>
            </div>
            <div class="model-info-item">
                <div class="model-info-label">Profondeur max</div>
                <div class="model-info-value">${data.max_depth || 'N/A'}</div>
            </div>
            <div class="model-info-item">
                <div class="model-info-label">Matchs historiques</div>
                <div class="model-info-value">${data.historical_matches || 0}</div>
            </div>
        `;
    } catch (error) {
        console.error('Model info error:', error);
    }
}

// Display Functions
function displayPredictions(predictions) {
    if (!predictions || predictions.length === 0) {
        elements.emptyState.style.display = 'block';
        elements.predictionsGrid.innerHTML = '';
        elements.predictionsCount.textContent = '0 matchs';
        return;
    }

    elements.emptyState.style.display = 'none';
    elements.predictionsCount.textContent = `${predictions.length} matchs`;

    elements.predictionsGrid.innerHTML = predictions.map((pred, index) => `
        <div class="prediction-card ${pred.has_value_bet ? 'has-value-bet' : ''} fade-in" style="animation-delay: ${index * 0.1}s">
            ${pred.sample ? '<span class="sample-match">📝 Exemple</span>' : ''}
            ${pred.has_value_bet ? `
                <span class="value-bet-badge">
                    💰 Value Bet +${pred.best_value_bet.edge}%
                </span>
            ` : ''}
            
            <div class="match-info">
                <div class="match-teams">
                    <div class="team">
                        <div class="team-name">${pred.home_team}</div>
                    </div>
                    <div class="vs">VS</div>
                    <div class="team">
                        <div class="team-name">${pred.away_team}</div>
                    </div>
                </div>
                <div class="match-date">
                    ${formatDate(pred.date)}
                </div>
            </div>

            <div class="odds-display">
                <div class="odds-item">
                    <div class="odds-label">Domicile</div>
                    <div class="odds-value">${pred.home_odds.toFixed(2)}</div>
                </div>
                <div class="odds-item">
                    <div class="odds-label">Nul</div>
                    <div class="odds-value">${pred.draw_odds.toFixed(2)}</div>
                </div>
                <div class="odds-item">
                    <div class="odds-label">Extérieur</div>
                    <div class="odds-value">${pred.away_odds.toFixed(2)}</div>
                </div>
            </div>

            <div class="probabilities">
                <div class="prob-item">
                    <div class="prob-header">
                        <span class="prob-label">🏠 Victoire Domicile</span>
                        <span class="prob-percent">${(pred.home_prob * 100).toFixed(1)}%</span>
                    </div>
                    <div class="prob-bar">
                        <div class="prob-fill home" style="width: ${pred.home_prob * 100}%"></div>
                    </div>
                </div>
                <div class="prob-item">
                    <div class="prob-header">
                        <span class="prob-label">🤝 Match Nul</span>
                        <span class="prob-percent">${(pred.draw_prob * 100).toFixed(1)}%</span>
                    </div>
                    <div class="prob-bar">
                        <div class="prob-fill draw" style="width: ${pred.draw_prob * 100}%"></div>
                    </div>
                </div>
                <div class="prob-item">
                    <div class="prob-header">
                        <span class="prob-label">✈️ Victoire Extérieur</span>
                        <span class="prob-percent">${(pred.away_prob * 100).toFixed(1)}%</span>
                    </div>
                    <div class="prob-bar">
                        <div class="prob-fill away" style="width: ${pred.away_prob * 100}%"></div>
                    </div>
                </div>
            </div>

            <div class="prediction-result">
                <div class="prediction-label">Prédiction</div>
                <div class="prediction-value">
                    ${getPredictionText(pred.prediction)}
                </div>
                <div class="confidence">
                    🎯 Confiance: ${(pred.confidence * 100).toFixed(0)}%
                </div>
            </div>

            ${pred.has_value_bet ? `
                <div class="prediction-result" style="background: rgba(16, 185, 129, 0.2); margin-top: 10px;">
                    <div class="prediction-label">💎 Value Bet détecté</div>
                    <div class="prediction-value" style="color: var(--success-color);">
                        ${getPredictionText(pred.best_value_bet.outcome)} @ ${pred.best_value_bet.odds.toFixed(2)}
                    </div>
                    <div class="confidence">
                        Edge: +${pred.best_value_bet.edge}% | EV: ${pred.best_value_bet.expected_value.toFixed(3)}
                    </div>
                </div>
            ` : ''}
        </div>
    `).join('');
}

function displayStats(stats) {
    elements.statsSection.style.display = 'block';
    elements.statsGrid.innerHTML = `
        <div class="stat-card">
            <div class="stat-value">${stats.total_matches}</div>
            <div class="stat-label">Matchs totaux</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${stats.home_wins}</div>
            <div class="stat-label">Victoires domicile</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${stats.draws}</div>
            <div class="stat-label">Matchs nuls</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${stats.away_wins}</div>
            <div class="stat-label">Victoires extérieur</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${stats.home_win_rate}%</div>
            <div class="stat-label">Taux victoires domicile</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">${stats.draw_rate}%</div>
            <div class="stat-label">Taux de nuls</div>
        </div>
    `;
}

function updateProgress(percent, status) {
    elements.progressFill.style.width = `${percent}%`;
    elements.progressPercent.textContent = `${percent}%`;
    elements.progressStatus.textContent = status;
}

function formatDate(dateString) {
    if (!dateString) return 'Date inconnue';
    
    const date = new Date(dateString);
    const options = { year: 'numeric', month: 'long', day: 'numeric', hour: '2-digit', minute: '2-digit' };
    return date.toLocaleDateString('fr-FR', options);
}

function getPredictionText(prediction) {
    const translations = {
        'home': 'Victoire Domicile',
        'away': 'Victoire Extérieur',
        'draw': 'Match Nul'
    };
    return translations[prediction] || prediction;
}

// UI Helper Functions
function setLoading(loading) {
    if (loading) {
        elements.loadingState.style.display = 'block';
        elements.predictionsGrid.innerHTML = '';
        elements.emptyState.style.display = 'none';
    } else {
        elements.loadingState.style.display = 'none';
    }
}

function showProgress(show) {
    elements.progressContainer.style.display = show ? 'block' : 'none';
    if (!show) {
        updateProgress(0, '');
    }
}

function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    
    const icons = {
        success: '✅',
        error: '❌',
        warning: '⚠️',
        info: 'ℹ️'
    };
    
    toast.innerHTML = `
        <span class="toast-icon">${icons[type] || icons.info}</span>
        <span class="toast-message">${message}</span>
    `;
    
    elements.toastContainer.appendChild(toast);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        toast.style.animation = 'slideIn 0.3s ease reverse';
        setTimeout(() => toast.remove(), 300);
    }, 5000);
}

// Simulate training progress (for demo purposes)
async function simulateTrainingProgress() {
    const steps = [
        { progress: 10, status: 'Initialisation...' },
        { progress: 25, status: 'Chargement des données...' },
        { progress: 40, status: 'Préparation des features...' },
        { progress: 55, status: 'Normalisation...' },
        { progress: 70, status: 'Entraînement du modèle...' },
        { progress: 85, status: 'Évaluation...' },
        { progress: 95, status: 'Sauvegarde...' },
        { progress: 100, status: 'Terminé !' }
    ];
    
    for (const step of steps) {
        updateProgress(step.progress, step.status);
        await new Promise(resolve => setTimeout(resolve, 300));
    }
}
