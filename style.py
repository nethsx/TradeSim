"""
style.py - the look of the dashboard (colours, fonts, cards, pills), all injected as CSS.

Design: warm off-white page, white rounded cards, big headlines, small uppercase labels,
black pill buttons with a lime accent. Pure Python: Streamlit just receives this CSS text.
"""

INK, MUTE, LINE, BG = "#111111", "#777777", "#E5E5E5", "#F5F5F2"
LIME, EMBER, VOLT, ALERT, UP = "#C6F550", "#FF7043", "#438DFF", "#F04444", "#1FA971"

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root { --ink:#111; --mute:#777; --line:#E5E5E5; --bg:#F5F5F2; --lime:#C6F550; --ember:#FF7043;
        --volt:#438DFF; --alert:#F04444; --up:#1FA971; }

/* ---- fonts (tags are listed one by one so icon fonts are left alone) ---- */
.stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th, .stApp button, .stApp input,
.stApp textarea, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp small,
.stApp [data-baseweb="select"] div { font-family: 'Manrope', 'Inter', system-ui, sans-serif; }

/* ---- page ---- */
.stApp { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], footer, #MainMenu { display: none !important; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1380px; }
::selection { background: var(--lime); color: #111; }

/* ---- sidebar ---- */
[data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarContent"] { padding-top: 1rem; }
.brand { display:flex; align-items:center; gap:12px; margin: 4px 0 18px 0; }
.brand .logo { width:40px; height:40px; border-radius:12px; background:#111; color:var(--lime);
               display:grid; place-items:center; font-weight:800; font-size:20px; }
.brand .name { font-weight:800; font-size:17px; letter-spacing:.01em; line-height:1.1; color:#111; }
.brand .sub { font-size:10px; font-weight:700; letter-spacing:.18em; color:var(--mute); }
.st-key-page [data-testid="stRadioGroup"] { gap: 4px; }
.st-key-page [data-testid="stRadioGroup"] > div { width: 100%; }
.st-key-page [data-testid="stRadioOption"] { width:100%; padding: 11px 18px; border-radius: 999px; margin:0;
                     cursor:pointer; background: transparent; border: none; transition: background .15s; }
.st-key-page [data-testid="stRadioOption"] p { font-weight:600; font-size:14.5px; color:#555; }
.st-key-page [data-testid="stRadioOption"]:hover { background:#F1F1EE; }
.st-key-page [data-testid="stRadioOption"][data-selected="true"] { background:#111; }
.st-key-page [data-testid="stRadioOption"][data-selected="true"] p { color:#fff; }
.side-card { background: var(--bg); border-radius: 22px; padding: 16px 18px; margin-top: 10px; }
.side-card .lbl { font-size:10.5px; font-weight:700; letter-spacing:.14em; color:var(--mute); text-transform:uppercase; }
.side-card .big { font-family:'Space Grotesk','Manrope',sans-serif; font-size:26px; font-weight:700; margin-top:2px; color:#111; }
.side-card .row { display:flex; justify-content:space-between; font-size:13px; margin-top:6px; color:#333; }

/* ---- top bar and headlines ---- */
.topbar { display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap; margin-bottom: 6px; }
.top-date { font-size:13px; color:var(--mute); }
.top-title { font-size:20px; font-weight:800; color:#111; }
.chips { display:flex; gap:8px; flex-wrap:wrap; }
.chip { display:inline-flex; align-items:center; gap:8px; background:#fff; border:1px solid var(--line);
        border-radius:999px; padding:8px 16px; font-size:13px; font-weight:600; color:#111; }
.chip .dot { width:9px; height:9px; border-radius:50%; background:var(--lime); border:1px solid #8DB82E; }
.eyebrow { font-size:11px; font-weight:700; letter-spacing:.16em; text-transform:uppercase; color:var(--mute); margin-top: 10px; }
.hero { font-family:'Space Grotesk','Manrope',sans-serif; font-weight:700; color:#111; line-height:1.02;
        letter-spacing:-0.035em; font-size: clamp(38px, 5vw, 64px); margin: 2px 0 14px 0; }
.hero.small { font-size: clamp(32px, 4vw, 48px); }
.sec-title { font-family:'Space Grotesk','Manrope',sans-serif; font-weight:700; font-size:22px; color:#111; margin: 2px 0 10px 0; }
.muted { color: var(--mute); font-size: 13.5px; }

/* ---- cards ---- */
[class*="st-key-card"] { background:#fff; border:1px solid var(--line); border-radius:28px; padding:22px 24px; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:24px; padding:18px 22px; }
[data-testid="stMetricLabel"] p { text-transform:uppercase; letter-spacing:.13em; font-size:11px; font-weight:700; color:var(--mute); }
[data-testid="stMetricValue"] { font-family:'Space Grotesk','Manrope',sans-serif; font-weight:700; letter-spacing:-0.02em; }
[data-testid="stMetricValue"] > div { font-size: 1.75rem; white-space: nowrap; overflow: visible; text-overflow: clip; }
[data-testid="stExpander"] { background:#fff; border:1px solid var(--line) !important; border-radius:24px; }
[data-testid="stExpander"] summary { padding: 14px 22px; font-weight:700; }
[data-testid="stAlert"] { border-radius: 20px; border: 1px solid var(--line); }

/* ---- buttons ---- */
.stButton > button, .stDownloadButton > button {
    border-radius:999px; height:44px; padding: 0 22px; font-weight:700; background:#fff; color:#111;
    border:1px solid var(--line); transition: all .15s; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color:#111; color:#111; transform: translateY(-1px); }
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--lime); color:#111; border:none; height:50px; font-size:15px; }
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
    filter: brightness(.95); color:#111; }
[data-testid="stSidebar"] .stButton > button { height:40px; padding: 0 12px; font-size:13.5px; }

/* ---- inputs ---- */
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
.stNumberInput input, .stDateInput > div > div { border-radius: 16px !important; }
[data-baseweb="select"] > div, [data-baseweb="input"] { background:#fff; border-color: var(--line) !important; }
[data-testid="stWidgetLabel"] p { font-size:11.5px; font-weight:700; letter-spacing:.1em; text-transform:uppercase; color:var(--mute); }
[data-baseweb="tag"] { background: var(--lime) !important; border-radius: 999px !important; }
[data-baseweb="tag"] span { color:#111 !important; font-weight:700; }

/* pill-style radios (Style / Range / Side / Order type) */
[data-testid="stRadioGroup"] { gap: 6px; flex-wrap: wrap; }
[data-testid="stRadioOption"] { background:#fff; border:1px solid var(--line); border-radius:999px; padding: 6px 16px; margin:0; cursor:pointer; }
[data-testid="stRadioOption"] > div > div:first-child { display:none; }
[data-testid="stRadioOption"] p { font-weight:700; font-size:13px; }
[data-testid="stRadioOption"][data-selected="true"] { background:#111; border-color:#111; }
[data-testid="stRadioOption"][data-selected="true"] p { color:#fff; }
[data-testid="stRadioOption"]:hover { border-color:#111; }

/* ---- tables ---- */
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:20px; overflow:hidden; }
table.wl { width:100%; border-collapse:collapse; font-size:14px; }
table.wl th { text-align:left; font-size:11px; font-weight:700; letter-spacing:.13em; text-transform:uppercase;
              color:var(--mute); padding: 4px 10px 12px 10px; border-bottom:1px solid var(--line); }
table.wl td { padding: 14px 10px; border-bottom:1px solid #F0F0EC; color:#111; }
table.wl tr:last-child td { border-bottom:none; }
table.wl td.num, table.wl th.num { text-align:right; font-variant-numeric: tabular-nums; }
table.wl .sym { font-weight:800; font-size:15px; }
table.wl .ltp { font-family:'Space Grotesk','Manrope',sans-serif; font-weight:700; font-size:17px; }
.pill { display:inline-block; border-radius:999px; padding:4px 12px; font-size:12.5px; font-weight:700; }
.pill.up { background: rgba(31,169,113,.13); color:#12875a; }
.pill.down { background: rgba(240,68,68,.12); color:#d23030; }
.pill.flat { background:#F0F0EC; color:#666; }
.pill.yes { background: var(--lime); color:#111; }
.pill.no { background:#F0F0EC; color:#777; }
.pill.warn { background: rgba(255,112,67,.15); color:#d4551f; }

/* ---- big numbers ---- */
.statrow { display:flex; gap:40px; flex-wrap:wrap; margin: 8px 0 14px 0; }
.stat .l { font-size:11px; font-weight:700; letter-spacing:.13em; text-transform:uppercase; color:var(--mute); }
.stat .v { font-family:'Space Grotesk','Manrope',sans-serif; font-weight:700; font-size:30px; letter-spacing:-0.02em; color:#111; margin-top:2px; }
.stat .s { font-size:12.5px; color:var(--mute); margin-top:2px; }

/* ---- overview cards ---- */
.novelty { padding: 0; }
.novelty .num { display:inline-grid; place-items:center; width:34px; height:34px; border-radius:50%; background:var(--lime);
                font-weight:800; font-size:14px; margin-bottom:12px; }
.novelty h3 { font-family:'Space Grotesk','Manrope',sans-serif; font-size:24px; font-weight:700; margin:0 0 8px 0; letter-spacing:-0.02em; }
.novelty p { color:#444; font-size:14.5px; line-height:1.6; margin:0 0 6px 0; }
.novelty p:last-child { margin-bottom: 18px; }
.snap { display:flex; justify-content:space-between; align-items:center; padding:12px 0; border-bottom:1px solid #F0F0EC; }
.snap:last-child { border-bottom:none; }
.snap .s { font-weight:800; }
.snap .p { font-family:'Space Grotesk','Manrope',sans-serif; font-weight:700; font-size:18px; margin-right:10px; }
.step { display:flex; gap:14px; align-items:flex-start; padding: 8px 0; }
.step .n { flex:0 0 30px; height:30px; border-radius:50%; background:#111; color:var(--lime); display:grid; place-items:center; font-weight:800; font-size:13px; }
.step b { display:block; font-size:15px; } .step span { color:var(--mute); font-size:13.5px; }
"""
