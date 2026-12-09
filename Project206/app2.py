import os
import base64
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from joblib import load

# ============================================================
#  Sematec Car Prediction System
# ============================================================
st.set_page_config(
    page_title="Sematec Car Prediction System",
    page_icon="🚗",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Bama_Model_Final.joblib")
PREP_PATH = os.path.join(BASE_DIR, "Bama_Preprocessor_Final.joblib")
DATA_CANDIDATES = [
    os.path.join(BASE_DIR, "Dataset", "bama.csv"),
    os.path.join(BASE_DIR, "bama.csv"),
    r"C:\Users\Lenovo\PycharmProjects\Project206\Dataset\bama.csv",
]
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

# Car photos (put them in the "assets" folder next to app.py):
#   assets/206.png   assets/207.png   assets/206sd.png   (png / jpg / jpeg / webp)
# Optional header logo: assets/sematec.png
CAR_IMAGES = {
    "206": ["206"],
    "207": ["207"],
    "206sd": ["206sd", "206_sd", "206-sd", "206SD"],
}
CAR_LABELS = {"206": "پژو ۲۰۶", "207": "پژو ۲۰۷", "206sd": "پژو ۲۰۶ SD"}
IMG_EXTS = ("png", "jpg", "jpeg", "webp")

NUMERIC = ["karkard", "year"]
CATEGORICAL = ["model", "title", "rang", "location"]

HAVALE = "حواله"  # rows / options containing this word are removed

# Colour name -> swatch colour (display only; the colour LIST comes from the trained model)
CAR_COLORS = {
    "سفید": "#f8fafc",
    "مشکی": "#111827",
    "نقره‌ای": "#cbd5e1",
    "خاکستری": "#6b7280",
    "نوک‌مدادی": "#374151",
    "سرمه‌ای": "#1e3a8a",
    "آبی": "#2563eb",
    "قرمز": "#dc2626",
    "زرشکی": "#7f1d1d",
    "بژ": "#d6c4a0",
    "قهوه‌ای": "#78350f",
    "سبز": "#16a34a",
    "زرد": "#facc15",
    "نارنجی": "#f97316",
    "طلایی": "#d4a017",
    "بادمجانی": "#4c1d95",
    "تیتانیوم": "#8d96a0",
    "زیتونی": "#6b7a2a",
    "مسی": "#b45f3c",
    "گیلاسی": "#9f1239",
    "یشمی": "#3f8f7a",
}

# The trained model's titles are only "پژو، 206" and "پژو، 207" (no SD value).
# If some of the "model" (تیپ) values are really 206 SD, list them here and the SD photo will be used,
# e.g. SD_MODELS = ["TU3"]
SD_MODELS = []

def swatch_hex(name: str) -> str:
    """Pick a swatch colour for a colour name coming from the dataset/model."""
    n = str(name).replace("\u200c", "").replace(" ", "")
    for key, val in CAR_COLORS.items():
        if key.replace("\u200c", "").replace(" ", "") in n:
            return val
    return "#94a3b8"


ACCENT = "#3b82f6"
ACCENT_2 = "#60a5fa"
PLOT_COLORS = ["#60a5fa", "#f59e0b", "#34d399", "#f472b6", "#a78bfa", "#fb7185"]


# ============================================================
#  Helpers
# ============================================================
def html(s: str):
    """Render HTML safely (strips indentation and blank lines so markdown doesn't break it)."""
    lines = [line.strip() for line in s.strip().splitlines() if line.strip()]
    st.markdown("\n".join(lines), unsafe_allow_html=True)


def flat(s: str) -> str:
    """Same as html() but returns the string (for st.markdown on columns)."""
    return "\n".join(line.strip() for line in s.strip().splitlines() if line.strip())


def fa(x) -> str:
    """Persian digits + Persian thousands separator."""
    return str(x).translate(str.maketrans("0123456789,", "۰۱۲۳۴۵۶۷۸۹٬"))


def money(x: float) -> str:
    return fa(f"{int(round(x)):,}")


def to_latin_digits(s: str) -> str:
    table = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    return str(s).translate(table)


def find_asset_b64(stems):
    """Return a base64 data-URI for the first existing image among the given stems."""
    for stem in stems:
        for ext in IMG_EXTS:
            path = os.path.join(ASSETS_DIR, f"{stem}.{ext}")
            if os.path.exists(path):
                with open(path, "rb") as f:
                    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
                    return f"data:image/{mime};base64," + base64.b64encode(f.read()).decode()
    return None


def car_kind(title, mdl):
    """Detect which photo to use: '206', '207' or '206sd' (None if unknown)."""
    t = to_latin_digits(f"{title} {mdl}").lower()
    has_sd = ("sd" in t) or ("اس دی" in t) or ("اس‌دی" in t) or ("اسدی" in t)
    if "207" in t:
        return "207"
    if "206" in t and str(mdl) in SD_MODELS:
        return "206sd"
    if has_sd:
        return "206sd"
    if "206" in t:
        return "206"
    return None


def style_fig(fig, height=460):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Vazirmatn, Tahoma, sans-serif", size=13, color="#e8eefc"),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
    return fig


def iqr_mask(s: pd.Series) -> pd.Series:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return (s >= q1 - 1.5 * iqr) & (s <= q3 + 1.5 * iqr)


# ============================================================
#  Styling
# ============================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;500;600;700;800&display=swap');

html, body, .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp input, .stApp button, .stApp textarea, .stApp li, .stApp td, .stApp th,
.stApp div[data-baseweb="select"] div {
    font-family: 'Vazirmatn', 'Tahoma', sans-serif !important;
}

.stApp {
    background:
        radial-gradient(1200px 600px at 80% -10%, rgba(59,130,246,0.18), transparent 60%),
        radial-gradient(900px 500px at 0% 100%, rgba(14,165,233,0.10), transparent 60%),
        linear-gradient(160deg, #060d22 0%, #0a1634 55%, #08122b 100%);
    color: #e8eefc;
}

header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

.block-container {
    direction: rtl;
    text-align: right;
    padding-top: 1.6rem;
    max-width: 1250px;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    direction: rtl;
    background: linear-gradient(180deg, #08112a 0%, #0b1736 100%);
    border-left: 1px solid rgba(96,165,250,0.15);
}
.side-brand { text-align:center; padding: 8px 0 4px 0; }
.side-brand .name {
    font-size: 30px; font-weight: 800; letter-spacing: 3px; color: #fff;
    font-family: 'Vazirmatn', sans-serif;
}
.side-brand .sub {
    font-size: 10px; letter-spacing: 2px; color: #93c5fd; font-weight: 700; margin-top: 4px;
}
.side-sep { height:1px; background: rgba(148,163,184,0.18); margin: 14px 0 18px 0; }

section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 10px; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: linear-gradient(135deg, #4f9cf0 0%, #5aa9f7 100%);
    border-radius: 12px;
    padding: 10px 14px;
    width: 100%;
    justify-content: center;
    border: 1px solid rgba(255,255,255,0.18);
    box-shadow: 0 4px 14px rgba(59,130,246,0.25);
    transition: all .18s ease;
    cursor: pointer;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 20px rgba(59,130,246,0.40);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    color: #fff !important; font-weight: 600; font-size: 13.5px; text-align:center; width:100%;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%);
    border: 1px solid #93c5fd;
    box-shadow: 0 0 0 2px rgba(147,197,253,0.35), 0 8px 22px rgba(37,99,235,0.5);
}
.side-cover { margin-top: 26px; padding-top: 16px; border-top: 1px solid rgba(148,163,184,0.18); }
.side-cover h4 { color:#fff; font-size: 14px; margin-bottom: 8px; }
.side-cover div { color:#cbd5e1; font-size: 13px; padding: 3px 0; }
.side-foot { margin-top: 26px; color:#64748b; font-size: 11px; letter-spacing: 1px; }

/* ---------- Header card ---------- */
.hero {
    direction: ltr;
    display:flex; align-items:center; justify-content:space-between; gap:18px;
    background: linear-gradient(135deg, rgba(30,58,110,0.55), rgba(15,30,66,0.55));
    border: 1px solid rgba(96,165,250,0.28);
    border-radius: 26px;
    padding: 18px 26px;
    box-shadow: 0 10px 40px rgba(2,8,23,0.55), inset 0 1px 0 rgba(255,255,255,0.06);
    backdrop-filter: blur(10px);
    margin-bottom: 30px;
}
.hero .logo {
    width: 74px; height: 74px; border-radius: 16px; background:#fff;
    display:flex; align-items:center; justify-content:center; overflow:hidden; flex: 0 0 auto;
    font-size: 36px;
}
.hero .logo.blue { background: linear-gradient(135deg,#1e40af,#2563eb); color:#fff; }
.hero .logo img { width:100%; height:100%; object-fit:contain; }
.hero .spacer { width: 74px; height: 74px; flex: 0 0 auto; }
.hero .mid { text-align:center; flex:1; }
.hero .mid h1 {
    margin:0; font-size: 34px; font-weight: 800; color:#fff; letter-spacing: .5px;
    font-family: 'Vazirmatn', sans-serif;
}
.hero .mid p { margin: 8px 0 0 0; color:#b6c6e6; font-size: 13px; direction: rtl; }

/* ---------- Titles ---------- */
.sec-title {
    font-size: 26px; font-weight: 800; color:#fff; margin: 4px 0 18px 0; text-align:right;
}
.sec-title small { font-size: 13px; color:#93c5fd; font-weight:500; margin-right:10px; }

/* ---------- Cards ---------- */
.card {
    background: linear-gradient(145deg, rgba(20,38,82,0.65), rgba(12,24,54,0.65));
    border: 1px solid rgba(96,165,250,0.18);
    border-radius: 18px; padding: 18px 20px;
    box-shadow: 0 8px 28px rgba(2,8,23,0.4);
}
.kpi .lbl { color:#9db2d9; font-size: 12.5px; margin-bottom: 6px; }
.kpi .val { color:#fff; font-size: 26px; font-weight: 800; }
.kpi .unit { color:#7dd3fc; font-size: 12px; margin-right: 4px; font-weight: 500; }

.result-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 18px;
    align-items: stretch;
    margin-top: 8px;
}
.car-shot {
    background: linear-gradient(145deg, rgba(20,38,82,0.65), rgba(12,24,54,0.65));
    border: 1px solid rgba(96,165,250,0.25);
    border-radius: 22px; padding: 16px;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    box-shadow: 0 8px 28px rgba(2,8,23,0.4);
}
.car-shot img { width: 100%; max-height: 240px; object-fit: contain; border-radius: 12px; }
.car-shot .cap { color:#bfdbfe; font-size: 14px; font-weight: 600; margin-top: 10px; }
.result {
    text-align:center;
    background: linear-gradient(135deg, rgba(37,99,235,0.35), rgba(14,165,233,0.18));
    border: 1px solid rgba(147,197,253,0.5);
    border-radius: 22px; padding: 26px 20px;
    box-shadow: 0 12px 40px rgba(37,99,235,0.35);
    display: flex; flex-direction: column; justify-content: center;
}
.result .t { color:#bfdbfe; font-size: 14px; }
.result .p { color:#fff; font-size: 46px; font-weight: 800; margin: 6px 0; line-height: 1.3; }
.result .u { color:#7dd3fc; font-size: 18px; font-weight: 600; }
.result .m { color:#cbd5e1; font-size: 13px; margin-top: 8px; }
.result .chips { margin-top: 12px; display:flex; gap:8px; justify-content:center; flex-wrap:wrap; }
.chip {
    display:inline-flex; align-items:center; gap:6px;
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.18);
    border-radius: 999px; padding: 4px 12px; color:#e8eefc; font-size: 12.5px;
}
.dot {
    display:inline-block; width:14px; height:14px; border-radius:50%;
    border: 1px solid rgba(255,255,255,0.55);
}
.swatch { display:flex; align-items:center; gap:8px; color:#cfe0ff; font-size: 12.5px; margin: -6px 0 10px 0; }

/* ---------- Widgets ---------- */
.stApp label p, .stApp [data-testid="stWidgetLabel"] p {
    color: #cfe0ff !important; font-size: 13px; text-align: right; width: 100%;
}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
.stNumberInput div[data-baseweb="input"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(148,163,184,0.25) !important;
    border-radius: 12px !important;
    color: #fff !important;
}
div[data-baseweb="select"] > div:hover, div[data-baseweb="input"] > div:hover {
    border-color: rgba(96,165,250,0.7) !important;
}
.stNumberInput input { text-align: right; direction: ltr; }
.stNumberInput button { background: rgba(255,255,255,0.05) !important; border-radius: 10px !important; }

div.stButton > button, div.stDownloadButton > button {
    background: linear-gradient(135deg, #3b82f6 0%, #60a5fa 100%);
    color: #fff; font-weight: 700; font-size: 15px;
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 14px; padding: 10px 34px;
    box-shadow: 0 8px 24px rgba(59,130,246,0.45);
    transition: all .18s ease;
}
div.stButton > button { width: 100%; }
div.stButton > button:hover, div.stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 30px rgba(59,130,246,0.65);
    border-color: #fff; color:#fff;
}

/* Columns flow right-to-left */
div[data-testid="stHorizontalBlock"] { direction: rtl; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 8px; direction: rtl; }
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.04); border-radius: 12px; padding: 8px 18px;
    border: 1px solid rgba(148,163,184,0.18); color:#cfe0ff;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg,#1d4ed8,#2563eb) !important; color:#fff !important;
    border-color:#93c5fd;
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

div[data-testid="stDataFrame"] { direction: ltr; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ============================================================
#  Loading: model, preprocessor, data
# ============================================================
@st.cache_resource(show_spinner=False)
def load_artifacts():
    model = load(MODEL_PATH)
    prep = load(PREP_PATH)
    return model, prep


@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="utf-8-sig")

    df = df.drop_duplicates()

    # price
    df["price"] = pd.to_numeric(
        df["price"].astype("string").str.replace(",", "", regex=False), errors="coerce"
    )

    # karkard
    if pd.api.types.is_numeric_dtype(df["karkard"]):
        df["karkard"] = pd.to_numeric(df["karkard"], errors="coerce")
    else:
        k_raw = df["karkard"].astype("string")
        zero_km = k_raw.str.contains("صفر کیلومتر", na=False)
        k = k_raw.str.extract(r"([\d,]+)")[0].str.replace(",", "", regex=False)
        df["karkard"] = pd.to_numeric(k, errors="coerce")
        df.loc[zero_km, "karkard"] = 0

    # body condition (rang)
    df["rang"] = (
        df["rang"].astype("string")
        .str.replace("وضعیت بدنه", "", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    df = df.drop(
        columns=["web_scraper_order", "price_2", "location_1", "web_scraper_start_url"],
        errors="ignore",
    )
    df = df.dropna(subset=["price"])
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    # remove "حواله" ads (title / model)
    havale_mask = pd.Series(False, index=df.index)
    for c in ("title", "model"):
        if c in df.columns:
            havale_mask |= df[c].astype("string").str.contains(HAVALE, regex=False, na=False)
    df = df[~havale_mask]

    for c in CATEGORICAL:
        if c in df.columns:
            s = df[c].astype(object)
            df[c] = s.where(df[c].notna(), np.nan)

    return df.reset_index(drop=True)


def find_data_path():
    custom = st.session_state.get("custom_data_path", "").strip()
    if custom and os.path.exists(custom):
        return custom
    for p in DATA_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


def feature_spec(prep):
    """Read numeric / categorical column names straight from the fitted preprocessor,
    so the app always sends exactly the columns the model was trained on."""
    num_cols, cat_cols = [], []
    for name, _t, cols in prep.transformers_:
        if name == "remainder" or isinstance(cols, slice):
            continue
        if isinstance(cols, str):
            cols = [cols]
        cols = [c for c in cols if isinstance(c, str)]
        if name == "cat":
            cat_cols += cols
        else:
            num_cols += cols
    return (num_cols or list(NUMERIC)), (cat_cols or list(CATEGORICAL))


def get_categories(prep, cat_cols) -> dict:
    enc = prep.named_transformers_["cat"]
    if hasattr(enc, "steps"):  # Pipeline -> take the encoder step
        enc = enc.steps[-1][1]
    cats = {}
    for name, values in zip(cat_cols, enc.categories_):
        cats[name] = sorted(v for v in values if isinstance(v, str) and HAVALE not in v)
    return cats


def predict_price(model, prep, values: dict) -> float:
    """values: inputs from the UI. Any model column not asked in the UI gets a default."""
    row = {}
    for c in NUMERIC:
        row[c] = float(values.get(c, DEFAULTS.get(c, 0.0)))
    for c in CATEGORICAL:
        row[c] = values.get(c, DEFAULTS.get(c, np.nan))
    x = pd.DataFrame([row])
    xs = prep.transform(x)
    return float(model.predict(xs)[0])


# ---- load artifacts (stop with a friendly message if missing) ----
try:
    MODEL, PREP = load_artifacts()
    NUMERIC, CATEGORICAL = feature_spec(PREP)
    CATS = get_categories(PREP, CATEGORICAL)
except FileNotFoundError:
    st.error(
        "فایل‌های مدل پیدا نشد. فایل‌های Bama_Model.joblib و Bama_Preprocessor.joblib "
        "را کنار app.py قرار بده (یا کد آموزش مدل را یک‌بار اجرا کن)."
    )
    st.stop()
except Exception as e:  # noqa
    st.error(f"خطا در بارگذاری مدل: {e}")
    st.stop()

DATA_PATH = find_data_path()
DF = None
if DATA_PATH:
    try:
        DF = load_data(DATA_PATH)
    except Exception as e:  # noqa
        st.warning(f"خواندن دیتاست ممکن نشد: {e}")


def build_defaults() -> dict:
    """Defaults for model columns that are not asked from the user (e.g. location)."""
    out = {}
    for c in CATEGORICAL:
        vals = CATS.get(c, [])
        pick = vals[0] if vals else np.nan
        if DF is not None and c in DF.columns:
            counts = DF[c].dropna().astype(str).value_counts()
            for v in counts.index:
                if v in vals:
                    pick = v
                    break
        out[c] = pick
    for c in NUMERIC:
        out[c] = float(DF[c].median()) if (DF is not None and c in DF.columns and DF[c].notna().any()) else 0.0
    return out


DEFAULTS = build_defaults()
COLOR_COL = "rang_khodro"
COLOR_IN_MODEL = COLOR_COL in CATEGORICAL and len(CATS.get(COLOR_COL, [])) > 0


# ============================================================
#  Sidebar
# ============================================================
PAGES = ["📊  نمای کلی", "🔮  تخمین قیمت", "📈  نمودارها (Scatter)", "🗂  داده‌ها", "⚙️  مدیریت مدل"]

with st.sidebar:
    html("""
    <div class="side-brand">
    <div class="name">Sematec</div>
    <div class="sub">CAR PREDICTION SYSTEM</div>
    </div>
    <div class="side-sep"></div>
    """)
    page = st.radio("منو", PAGES, label_visibility="collapsed")
    html("""
    <div class="side-cover">
    <h4>خودروهای تحت پوشش</h4>
    <div>Peugeot 206</div>
    <div>Peugeot 206 SD</div>
    <div>Peugeot 207</div>
    </div>
    <div class="side-foot">SEMATEC · CAR PREDICTION</div>
    """)
    with st.expander("تنظیمات مسیر دیتا"):
        st.text_input("مسیر فایل bama.csv", key="custom_data_path", placeholder=r"C:\...\bama.csv")
        st.caption("بعد از تغییر مسیر، Enter بزن.")


# ============================================================
#  Header (lion logo removed)
# ============================================================
sematec_logo = find_asset_b64(["sematec"])
right_logo = f'<img src="{sematec_logo}">' if sematec_logo else "🤖"

html(f"""
<div class="hero">
<div class="spacer"></div>
<div class="mid">
<h1>Sematec Car Prediction System</h1>
<p>سامانه هوشمند تحلیل بازار و پیش‌بینی قیمت خودروهای پژو ۲۰۶ و ۲۰۷</p>
</div>
<div class="logo blue">{right_logo}</div>
</div>
""")


def need_data():
    if DF is None:
        st.info(
            "برای این بخش دیتاست لازم است. فایل bama.csv را در پوشه‌ی Dataset کنار app.py "
            "بگذار یا مسیرش را از «تنظیمات مسیر دیتا» در سایدبار وارد کن."
        )
        return True
    return False


def kpi(label, value, unit=""):
    return flat(f"""
    <div class="card kpi">
    <div class="lbl">{label}</div>
    <div class="val">{value}<span class="unit">{unit}</span></div>
    </div>
    """)


# ============================================================
#  Page: Overview
# ============================================================
if page == PAGES[0]:
    html('<div class="sec-title">نمای کلی بازار</div>')
    if not need_data():
        d = DF
        c1, c2, c3, c4 = st.columns(4)
        # c1.markdown(kpi("تعداد آگهی‌ها", fa(f"{len(d):,}")), unsafe_allow_html=True)
        c2.markdown(kpi("میانه قیمت", money(d["price"].median() / 1e6), "میلیون تومان"), unsafe_allow_html=True)
        km = d["karkard"].dropna()
        c3.markdown(kpi("میانگین کارکرد", fa(f"{int(km.mean()):,}") if len(km) else "-", "km"), unsafe_allow_html=True)
        yr = d["year"].dropna()
        c4.markdown(
            kpi("بازه سال ساخت", f"{fa(int(yr.min()))} تا {fa(int(yr.max()))}" if len(yr) else "-"),
            unsafe_allow_html=True,
        )
        st.write("")

        a, b = st.columns(2)
        with a:
            dd = d[iqr_mask(d["price"])]
            fig = px.histogram(dd, x="price", nbins=40, title="توزیع قیمت", color_discrete_sequence=[ACCENT_2])
            fig.update_xaxes(title="قیمت (تومان)")
            fig.update_yaxes(title="تعداد")
            st.plotly_chart(style_fig(fig, 380), key="ov_hist")
        with b:
            if "title" in d.columns:
                cnt = d["title"].value_counts().head(8).reset_index()
                cnt.columns = ["title", "count"]
                fig = px.bar(cnt, x="title", y="count", title="تعداد آگهی به تفکیک خودرو",
                             color_discrete_sequence=[ACCENT])
                fig.update_xaxes(title="")
                fig.update_yaxes(title="تعداد")
                st.plotly_chart(style_fig(fig, 380), key="ov_bar")

        yy = d.dropna(subset=["year"])
        yy = yy[iqr_mask(yy["price"])]
        if len(yy):
            fig = px.box(yy, x=yy["year"].astype(int).astype(str), y="price",
                         title="قیمت بر اساس سال ساخت", color_discrete_sequence=[ACCENT_2])
            fig.update_xaxes(title="سال ساخت (شمسی)")
            fig.update_yaxes(title="قیمت (تومان)")
            st.plotly_chart(style_fig(fig, 420), key="ov_box")


# ============================================================
#  Page: Prediction
# ============================================================
elif page == PAGES[1]:
    html('<div class="sec-title">تخمین هوشمند قیمت خودرو</div>')

    titles = CATS["title"]
    if not titles:
        st.error("لیست خودروها در مدل خالی است.")
        st.stop()
    if not CATS["rang"]:
        st.error("لیست وضعیت بدنه در مدل خالی است.")
        st.stop()

    # default values / ranges
    if DF is not None and DF["year"].notna().any():
        y_min, y_max = int(DF["year"].min()), int(DF["year"].max())
    else:
        y_min, y_max = 1370, 1405
    y_default = min(max(1401, y_min), y_max)

    col_r, col_l = st.columns(2)  # RTL: first column is on the right

    with col_r:
        title = st.selectbox("مدل خودرو", titles)
        # types available for chosen car
        types = CATS["model"]
        if DF is not None and "model" in DF.columns:
            t_data = sorted(DF.loc[DF["title"] == title, "model"].dropna().unique().tolist())
            t_data = [t for t in t_data if t in CATS["model"]]
            if t_data:
                types = t_data
        if not types:
            st.error("لیست تیپ‌ها در مدل خالی است.")
            st.stop()
        mdl = st.selectbox("تیپ", types)
        year = st.number_input("سال ساخت (شمسی)", min_value=y_min, max_value=y_max,
                               value=y_default, step=1)
        karkard = st.number_input("کارکرد (کیلومتر)", min_value=0, max_value=2_000_000,
                                  value=50_000, step=1000)

    with col_l:
        color_options = CATS[COLOR_COL] if COLOR_IN_MODEL else list(CAR_COLORS.keys())
        color_name = st.selectbox("رنگ خودرو", color_options)
        color_hex = swatch_hex(color_name)
        html(f"""
        <div class="swatch"><span class="dot" style="background:{color_hex}"></span>{color_name}</div>
        """)
        rang = st.selectbox("وضعیت بدنه", CATS["rang"])
        st.caption("لیست‌ها دقیقاً از مقادیری ساخته شده‌اند که مدل هنگام آموزش دیده است.")

    st.write("")
    _, mid, _ = st.columns([1, 1, 1])
    with mid:
        go_btn = st.button("محاسبه قیمت خودرو")

    if go_btn:
        try:
            values = {"karkard": karkard, "year": year, "model": mdl, "title": title, "rang": rang}
            if COLOR_IN_MODEL:
                values[COLOR_COL] = color_name
            price = predict_price(MODEL, PREP, values)
        except Exception as e:  # noqa
            st.error(f"خطا در پیش‌بینی: {e}")
            st.stop()

        # car photo (206 / 207 / 206 SD)
        kind = car_kind(title, mdl)
        car_img = find_asset_b64(CAR_IMAGES[kind]) if kind else None
        if car_img:
            img_block = (
                f'<div class="car-shot"><img src="{car_img}">'
                f'<div class="cap">{CAR_LABELS[kind]}</div></div>'
            )
        else:
            img_block = ""
            if kind:
                st.caption(f"عکس خودرو پیدا نشد؛ فایل {CAR_IMAGES[kind][0]}.png را در پوشه‌ی assets بگذار.")

        if price <= 0:
            if img_block:
                html(f'<div class="result-grid">{img_block}</div>')
            st.warning("مدل برای این ترکیب مقدار غیرمنطقی (منفی) برگرداند؛ ترکیب ورودی در داده‌ها کم‌نمونه است.")
        else:
            price_txt = money(price)
            price_m = fa(f"{price / 1e6:,.1f}")
            html(f"""
            <div class="result-grid">
            {img_block}
            <div class="result">
            <div class="t">قیمت تخمینی خودرو</div>
            <div class="p">{price_txt}</div>
            <div class="u">تومان</div>
            <div class="m">≈ {price_m} میلیون تومان</div>
            <div class="chips">
            <span class="chip"><span class="dot" style="background:{color_hex}"></span>رنگ: {color_name}</span>
            <span class="chip">وضعیت بدنه: {rang}</span>
            </div>
            </div>
            </div>
            """)
            if not COLOR_IN_MODEL:
                st.caption("رنگ خودرو فعلاً روی عدد تخمین اثری ندارد، چون مدل با این ویژگی آموزش ندیده است.")

            # similar cars comparison
            if DF is not None:
                sim = DF[(DF["title"] == title)]
                sim_year = sim[(sim["year"] >= year - 1) & (sim["year"] <= year + 1)]
                st.write("")
                k1, k2, k3 = st.columns(3)
                k1.markdown(kpi("آگهی‌های مشابه (±۱ سال)", fa(len(sim_year))), unsafe_allow_html=True)
                if len(sim_year):
                    k2.markdown(kpi("میانه قیمت مشابه‌ها", money(sim_year["price"].median() / 1e6), "میلیون"),
                                unsafe_allow_html=True)
                    diff = price - sim_year["price"].median()
                    k3.markdown(kpi("اختلاف با میانه", ("+" if diff >= 0 else "−") + money(abs(diff) / 1e6), "میلیون"),
                                unsafe_allow_html=True)

                plot_df = sim.dropna(subset=["karkard", "price"])
                plot_df = plot_df[iqr_mask(plot_df["price"])] if len(plot_df) > 10 else plot_df
                if len(plot_df):
                    fig = px.scatter(plot_df, x="karkard", y="price", opacity=0.55,
                                     title=f"موقعیت قیمت پیش‌بینی‌شده نسبت به بازار ({title})",
                                     color_discrete_sequence=[ACCENT_2])
                    fig.add_trace(go.Scatter(
                        x=[karkard], y=[price], mode="markers", name="پیش‌بینی شما",
                        marker=dict(size=18, color="#f59e0b", symbol="star",
                                    line=dict(color="white", width=1.5)),
                    ))
                    fig.update_xaxes(title="کارکرد (km)")
                    fig.update_yaxes(title="قیمت (تومان)")
                    st.plotly_chart(style_fig(fig, 440), key="pred_scatter")


# ============================================================
#  Page: Pairwise scatter plots
# ============================================================
elif page == PAGES[2]:
    html('<div class="sec-title">نمودارهای پراکندگی <small>رابطه دو‌به‌دو قیمت با هر ویژگی</small></div>')
    if not need_data():
        d = DF.copy()

        o1, o2, o3 = st.columns(3)
        drop_out = o1.checkbox("حذف داده‌های پرت قیمت (IQR)", value=True)
        color_by = o2.selectbox("رنگ‌بندی بر اساس", ["بدون رنگ‌بندی", "خودرو", "تیپ", "وضعیت بدنه"])
        top_n = o3.slider("حداکثر دسته (برای ستون‌های متنی)", 5, 40, 15)

        if drop_out:
            d = d[iqr_mask(d["price"])]

        color_col = {"بدون رنگ‌بندی": None, "خودرو": "title", "تیپ": "model", "وضعیت بدنه": "rang"}[color_by]

        specs = [
            ("قیمت و کارکرد", "karkard", "num", "کارکرد (km)"),
            ("قیمت و سال ساخت", "year", "num", "سال ساخت (شمسی)"),
            ("قیمت و وضعیت بدنه", "rang", "cat", "وضعیت بدنه"),
            ("قیمت و تیپ", "model", "cat", "تیپ"),
            ("قیمت و خودرو", "title", "cat", "خودرو"),
        ]
        tabs = st.tabs([s[0] for s in specs])

        for tab, (label, col, kind, xlabel) in zip(tabs, specs):
            with tab:
                if col not in d.columns:
                    st.info("این ستون در دیتاست وجود ندارد.")
                    continue
                cols = ["price", col] + ([color_col] if color_col and color_col != col else [])
                dd = d[cols].dropna().copy()
                if dd.empty:
                    st.info("داده‌ای برای نمایش نیست.")
                    continue
                if color_col:
                    dd[color_col] = dd[color_col].astype(str)

                if kind == "num":
                    if drop_out and col == "karkard":
                        dd = dd[iqr_mask(dd[col])]
                    fig = px.scatter(dd, x=col, y="price", color=color_col, opacity=0.6,
                                     title=label, color_discrete_sequence=PLOT_COLORS)
                else:
                    dd[col] = dd[col].astype(str)
                    top = dd[col].value_counts().head(top_n).index
                    dd = dd[dd[col].isin(top)]
                    fig = px.strip(dd, x=col, y="price", color=color_col, title=label,
                                   color_discrete_sequence=PLOT_COLORS)
                    fig.update_traces(marker=dict(opacity=0.6, size=6))
                fig.update_xaxes(title=xlabel)
                fig.update_yaxes(title="قیمت (تومان)")
                st.plotly_chart(style_fig(fig, 500), key=f"sc_{col}")

        # correlation of numeric features
        num_df = d[["price", "karkard", "year"]].dropna()
        if len(num_df) > 2:
            corr = num_df.corr()
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="Blues",
                            title="ماتریس همبستگی (ویژگی‌های عددی)")
            st.plotly_chart(style_fig(fig, 380), key="sc_corr")


# ============================================================
#  Page: Data
# ============================================================
elif page == PAGES[3]:
    html('<div class="sec-title">داده‌ها</div>')
    if not need_data():
        d = DF
        sel_title = st.multiselect("فیلتر خودرو", sorted(d["title"].dropna().unique().tolist()))
        view = d[d["title"].isin(sel_title)] if sel_title else d
        st.caption(f"تعداد ردیف‌ها: {fa(len(view))}")
        st.dataframe(view, height=520)
        st.download_button(
            "دانلود CSV",
            view.to_csv(index=False).encode("utf-8-sig"),
            file_name="bama_filtered.csv",
            mime="text/csv",
        )


# ============================================================
#  Page: Model management
# ============================================================
else:
    html('<div class="sec-title">مدیریت مدل</div>')

    def fdate(p):
        try:
            return datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M")
        except OSError:
            return "-"

    n_features = len(PREP.get_feature_names_out())
    c1, c2, c3 = st.columns(3)
    c1.markdown(kpi("نوع مدل", "Linear Regression"), unsafe_allow_html=True)
    c2.markdown(kpi("تعداد ویژگی‌ها (بعد از One-Hot)", fa(n_features)), unsafe_allow_html=True)
    c3.markdown(kpi("آخرین به‌روزرسانی مدل", fa(fdate(MODEL_PATH))), unsafe_allow_html=True)
    st.write("")

    # in-sample metrics (model was finally trained on the whole data)
    if DF is not None:
        try:
            tmp = DF.dropna(subset=NUMERIC + ["price"])
            xs = PREP.transform(tmp[NUMERIC + CATEGORICAL])
            pred = MODEL.predict(xs)
            err = tmp["price"].values - pred
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            ss_res = float(np.sum(err ** 2))
            ss_tot = float(np.sum((tmp["price"].values - tmp["price"].mean()) ** 2))
            r2 = 1 - ss_res / ss_tot if ss_tot else float("nan")
            m1, m2, m3 = st.columns(3)
            m1.markdown(kpi("MAE", money(mae / 1e6), "میلیون"), unsafe_allow_html=True)
            m2.markdown(kpi("RMSE", money(rmse / 1e6), "میلیون"), unsafe_allow_html=True)
            m3.markdown(kpi("R²", fa(f"{r2:.3f}")), unsafe_allow_html=True)
            st.caption("این معیارها روی کل داده (in-sample) محاسبه شده‌اند، چون مدل نهایی روی کل داده آموزش دیده است.")
        except Exception as e:  # noqa
            st.caption(f"محاسبه معیارها ممکن نشد: {e}")

    st.write("")
    names = PREP.get_feature_names_out()
    coef = pd.DataFrame({"Feature": names, "Coefficient": np.ravel(MODEL.coef_)})
    coef["abs"] = coef["Coefficient"].abs()
    topc = coef.sort_values("abs", ascending=False).head(20).sort_values("Coefficient")
    fig = px.bar(topc, x="Coefficient", y="Feature", orientation="h",
                 title="۲۰ ضریب تاثیرگذار مدل", color="Coefficient",
                 color_continuous_scale="RdBu")
    st.plotly_chart(style_fig(fig, 640), key="mm_coef")

    with st.expander("جدول کامل ضرایب"):
        st.dataframe(coef.drop(columns="abs").sort_values("Coefficient", ascending=False))
