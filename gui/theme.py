"""
gui/theme.py - Sleek True Black and White styling with crisp financial accents.
"""

# Sleek True Black Color Palette
DARK_BG = "#000000"        # Pure OLED Black
DARK_CARD = "#0C0C0C"      # Deep neutral black/charcoal
DARK_BORDER = "#1F1F1F"    # Crisp subtle dark border
DARK_TEXT = "#FFFFFF"      # Crisp bright white
DARK_MUTED = "#9CA3AF"     # Neutral muted gray

LIGHT_BG = "#F8FAFC"
LIGHT_CARD = "#FFFFFF"
LIGHT_BORDER = "#E2E8F0"
LIGHT_TEXT = "#0F172A"
LIGHT_MUTED = "#64748B"

# Accents - Green used strictly where required (positive/buy), Red for negative/sell
GREEN = "#10B981"          # Positive P&L, Buy, Up
RED = "#EF4444"            # Negative P&L, Sell, Down
WHITE = "#FFFFFF"          # Headers, Primary Numbers, Standard Text

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    letter-spacing: -0.01em;
    margin: 0;
    padding: 0;
    overflow-x: hidden;
}

.body--dark {
    background: #000;
}

.body--light {
    background: #f8fafc;
}

.tradesim-login {
    min-height: calc(100dvh - 2rem);
}

.tradesim-content {
    background: inherit;
}

.q-badge.tradesim-muted-badge {
    color: #475569;
}

.body--dark .q-badge.tradesim-muted-badge {
    color: #A3A3A3;
}

.tradesim-nav-button {
    border-inline-start: 2px solid transparent;
    border-radius: 8px;
    transition: background-color 120ms ease, color 120ms ease, border-color 120ms ease;
    color: #64748b;
}

.body--dark .tradesim-nav-button {
    color: #a3a3a3;
}

.tradesim-nav-button:hover,
.tradesim-nav-button.tradesim-nav-active {
    background: rgba(16, 185, 129, 0.12);
    color: #065f46;
}

.body--dark .tradesim-nav-button:hover,
.body--dark .tradesim-nav-button.tradesim-nav-active {
    color: #a7f3d0;
}

.tradesim-nav-button.tradesim-nav-active {
    border-inline-start-color: #10b981;
}

.tradesim-nav-button:focus-visible {
    outline: 2px solid #10b981;
    outline-offset: -2px;
}

@media (prefers-reduced-motion: reduce) {
    .tradesim-nav-button {
        transition: none;
    }
}

@media (max-width: 900px) {
    .tradesim-workspace.row {
        flex-direction: column;
        gap: 0;
    }

    .tradesim-sidebar {
        width: 100%;
        min-height: 0;
        border: 0;
    }

    .tradesim-sidebar > :last-child {
        display: none;
    }

    .tradesim-nav.column {
        flex-direction: row;
        flex-wrap: nowrap;
        overflow-x: auto;
    }

    .tradesim-nav-button {
        width: auto;
        flex: 0 0 auto;
    }
}

.font-mono {
    font-family: 'JetBrains Mono', monospace !important;
}

/* Custom sleek scrollbars */
::-webkit-scrollbar {
    width: 5px;
    height: 5px;
}
::-webkit-scrollbar-track {
    background: #000000;
}
::-webkit-scrollbar-thumb {
    background: #27272A;
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: #3F3F46;
}

/* Table styling helpers */
.trading-table th {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #9CA3AF;
}

.trading-table td {
    font-size: 0.85rem;
}

/* Card hover and border utility */
.sleek-card {
    background-color: #0A0A0A !important;
    border: 1px solid #1E1E1E !important;
}

/* Ensure contrast on white toggle buttons & active toggle pills */
.q-btn-toggle .bg-white,
.q-btn-toggle .bg-white *,
.q-btn-toggle .text-black,
.q-btn-toggle > .q-btn--active,
.q-btn-toggle > .q-btn--active * {
    color: #000000 !important;
    font-weight: 700 !important;
}
"""
