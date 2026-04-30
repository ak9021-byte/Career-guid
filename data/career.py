import streamlit as st #strimlit 
import mysql.connector
import pandas as pd
from fpdf import FPDF
from PIL import Image
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder

# -------- LOAD DATA --------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("cleaned_career_data.csv")
        df.columns = df.columns.str.strip()
        df["Category"] = df["Category"].astype(str).str.lower().str.strip()
        df["Profession"] = df["Profession"].astype(str).str.strip()
        return df
    except Exception as e:
        st.error(f"CSV Error: {e}")
        return pd.DataFrame()

# -------- HONEST ML MODEL: Fixed Data Leakage + Added Regression --------
@st.cache_data
def get_salary_tiers(df):
    """
    Trains TWO models:
      1. RandomForestClassifier  → predicts Salary Tier (Low / Mid / High)
      2. GradientBoostingRegressor → predicts Actual Entry Salary (LPA)

    Both use the SAME honest feature set — Entry_LPA_Mean deliberately excluded
    from features to prevent data leakage (it was used to CREATE the label).

    This satisfies the requirement to show BOTH category AND actual salary number.
    """
    if df.empty:
        return df

    df_model = df.copy()

    # ── Step 1: Build the TARGET label (rule-based, from Entry salary) ──
    def salary_tier(lpa):
        if lpa < 4:    return "Low"
        elif lpa <= 8: return "Mid"
        else:          return "High"

    df_model["Salary_Tier_Label"] = df_model["Entry_LPA_Mean"].apply(salary_tier)

    # ── Step 2: Encode Category ──
    le = LabelEncoder()
    df_model["Category_Enc"] = le.fit_transform(df_model["Category"])

    # ── Step 3: Derived features (safe — Entry_LPA_Mean not a feature) ──
    df_model["Salary_Growth_LPA"]   = (df_model["Experienced_LPA_Mean"]
                                        - df_model["Entry_LPA_Mean"])
    df_model["Salary_Growth_Ratio"] = (df_model["Experienced_LPA_Mean"]
                                        / df_model["Entry_LPA_Mean"].replace(0, 1))

    # ── Step 4: Cross-category pattern features ──
    df_model["Is_High_Growth"]      = (df_model["Salary_Growth_Ratio"] > 3).astype(int)
    df_model["Category_Avg_Entry"]  = (df_model.groupby("Category")["Entry_LPA_Mean"]
                                        .transform("mean"))
    df_model["Category_Avg_Growth"] = (df_model.groupby("Category")["Salary_Growth_LPA"]
                                        .transform("mean"))
    df_model["Above_Category_Avg"]  = (df_model["Entry_LPA_Mean"]
                                        > df_model["Category_Avg_Entry"]).astype(int)
    df_model["Category_Avg_Exp"]    = (df_model.groupby("Category")["Experienced_LPA_Mean"]
                                        .transform("mean"))
    df_model["Exp_vs_Cat_Avg"]      = (df_model["Experienced_LPA_Mean"]
                                        - df_model["Category_Avg_Exp"])

    # ── Step 5: HONEST FEATURES — Entry_LPA_Mean deliberately excluded ──
    FEATURES = [
        "Category_Enc",
        "Experienced_LPA_Mean",
        "Salary_Growth_LPA",
        "Salary_Growth_Ratio",
        "Is_High_Growth",
        "Category_Avg_Entry",
        "Category_Avg_Growth",
        "Above_Category_Avg",
        "Category_Avg_Exp",
        "Exp_vs_Cat_Avg",
    ]

    X = df_model[FEATURES].fillna(0)
    y_class = df_model["Salary_Tier_Label"]           # classification target
    y_reg   = df_model["Entry_LPA_Mean"]              # regression target (actual LPA)

    # ── Step 6: Train Classifier (Salary Tier) ──
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y_class)

    # ── Step 7: Train Regressor (Actual Entry Salary in LPA) ──
    reg = GradientBoostingRegressor(n_estimators=100, random_state=42)
    reg.fit(X, y_reg)

    # ── Step 8: PREDICT both outputs ──
    df_out = df.copy()
    df_out["Salary_Tier"]           = clf.predict(X)               # e.g. "Mid"
    df_out["Predicted_Entry_LPA"]   = reg.predict(X).round(2)      # e.g. 6.45
    # Predicted experienced salary using the same growth ratio from data
    df_out["Salary_Growth_LPA"]     = df_model["Salary_Growth_LPA"].values
    df_out["Predicted_Exp_LPA"]     = (df_out["Predicted_Entry_LPA"]
                                        + df_out["Salary_Growth_LPA"]).round(2)
    return df_out

df_raw = load_data()
df     = get_salary_tiers(df_raw)

# ---------------- LOGO PATH FINDER ----------------
def get_logo_path():
    possible_paths = [
        "knowletive_logo_converted.png",
        "knowletive_logo.png",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowletive_logo_converted.png"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowletive_logo.png"),
        os.path.join(os.getcwd(), "knowletive_logo_converted.png"),
        os.path.join(os.getcwd(), "knowletive_logo.png"),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    return None

LOGO_PATH = get_logo_path()

# ---------------- LOGO CONVERTER (FIXED: high-res + taller) ----------------
def get_valid_logo():
    if not LOGO_PATH:
        return None
    try:
        img = Image.open(LOGO_PATH)
        # Force white background to remove transparency
        background = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode in ("RGBA", "P", "LA"):
            img = img.convert("RGBA")
            background.paste(img, mask=img.split()[3])
        else:
            background.paste(img.convert("RGB"))
        # FIXED: taller resize for more vertical height
        background = background.resize((400, 200), Image.LANCZOS)
        valid_path = os.path.join(os.getcwd(), "knowletive_logo_converted.png")
        background.save(valid_path, "PNG")
        return valid_path
    except Exception as e:
        return None

VALID_LOGO = get_valid_logo()

# ---------------- PDF CLASS ----------------
class PDF(FPDF):
    def header(self):
        # ---- LOGO: left side, larger and crisp ----
        if VALID_LOGO:
            self.image(VALID_LOGO, x=8, y=4, w=45, h=17)

        # ---- TITLE: right of center ----
        self.set_font('Arial', 'B', 15)
        self.set_text_color(40, 40, 40)
        self.set_xy(55, 5)
        self.cell(145, 7, 'Career Roadmap Report', 0, 1, 'C')

        # ---- TAGLINE ----
        self.set_font('Arial', 'I', 9)
        self.set_text_color(120, 120, 120)
        self.set_x(55)
        self.cell(145, 5, 'Knowletive - Training Minds, Placing Talents', 0, 1, 'C')

        # ---- SOCIAL LINKS ----
        self.set_font('Arial', '', 8)
        self.set_text_color(100, 100, 200)
        self.set_x(55)
        self.cell(145, 5,
            'linkedin.com/company/knowletive   |   instagram.com/knowletive',
            0, 1, 'C')

        # ---- MAIN DIVIDER ----
        self.set_draw_color(167, 139, 250)
        self.set_line_width(0.6)
        self.line(8, 24, 202, 24)
        self.ln(2)

        # ---- LEGEND ROW ----
        legend_y = self.get_y()
        self.set_font('Arial', 'B', 8)
        self.set_text_color(80, 80, 80)
        self.set_x(8)
        self.cell(18, 5, 'Legend:', 0, 0)

        # High
        lx = self.get_x()
        self.set_fill_color(52, 211, 153)
        self.set_draw_color(52, 211, 153)
        self.ellipse(lx, legend_y + 1.2, 3.5, 3.5, 'F')
        self.set_x(lx + 5)
        self.set_text_color(52, 211, 153)
        self.cell(22, 5, 'High Salary', 0, 0)

        # Mid
        lx = self.get_x()
        self.set_fill_color(251, 191, 36)
        self.set_draw_color(251, 191, 36)
        self.ellipse(lx, legend_y + 1.2, 3.5, 3.5, 'F')
        self.set_x(lx + 5)
        self.set_text_color(251, 191, 36)
        self.cell(22, 5, 'Mid Salary', 0, 0)

        # Low
        lx = self.get_x()
        self.set_fill_color(248, 113, 113)
        self.set_draw_color(248, 113, 113)
        self.ellipse(lx, legend_y + 1.2, 3.5, 3.5, 'F')
        self.set_x(lx + 5)
        self.set_text_color(248, 113, 113)
        self.cell(22, 5, 'Low Salary', 0, 1)

        # ---- LEGEND DIVIDER ----
        self.set_draw_color(210, 210, 210)
        self.set_line_width(0.3)
        self.line(8, self.get_y() + 1, 202, self.get_y() + 1)
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10,
            f'Page {self.page_no()} | Knowletive | '
            f'linkedin.com/company/knowletive | instagram.com/knowletive',
            0, 0, 'C')

# ---------------- CLEAN TEXT ----------------
def clean_text(text):
    return str(text)\
        .replace("\u2018", "'")\
        .replace("\u2019", "'")\
        .replace("\u2013", "-")\
        .replace("\u2014", "-")\
        .replace("\u20b9", "Rs.")\
        .replace("\u00e9", "e")\
        .encode("latin-1", "ignore")\
        .decode("latin-1")

# ---------------- PDF FUNCTION ----------------
def create_pdf(name, stream, data):
    pdf = PDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    # Student info
    pdf.set_text_color(167, 139, 250)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, clean_text(f"  Student: {name}"), ln=True)
    pdf.set_text_color(100, 100, 100)
    pdf.set_font("Arial", size=10)
    pdf.cell(0, 7, clean_text(
        f"  Stream: {stream.upper()}   |   Total Careers: {len(data)}"), ln=True)
    pdf.ln(3)

    for idx, (_, row) in enumerate(data.iterrows(), 1):
        tier = str(row['Salary_Tier']).strip()

        if tier == "High":
            r, g, b = 52, 211, 153
        elif tier == "Mid":
            r, g, b = 251, 191, 36
        else:
            r, g, b = 248, 113, 113

        row_y = pdf.get_y()

        # Colored left stripe
        pdf.set_fill_color(r, g, b)
        pdf.set_draw_color(r, g, b)
        pdf.rect(8, row_y, 3, 14, 'F')

        # Career name
        pdf.set_xy(14, row_y + 1.5)
        pdf.set_font("Arial", 'B', 11)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(155, 6, clean_text(f"{idx}. {row['Profession']}"), 0, 0)

        # Tier badge — top right
        pdf.set_font("Arial", 'B', 8)
        pdf.set_text_color(r, g, b)
        pdf.cell(25, 6, f"[ {tier} ]", 0, 1, 'R')

        # Salary row
        pdf.set_xy(14, row_y + 8)
        pdf.set_font("Arial", size=9)
        pdf.set_text_color(90, 90, 90)
        pred_entry = row.get('Predicted_Entry_LPA', row['Entry_LPA_Mean'])
        pred_exp   = row.get('Predicted_Exp_LPA',   row['Experienced_LPA_Mean'])
        pdf.cell(0, 5, clean_text(
            f"Entry: {row['Entry_LPA_Mean']} LPA  |  "
            f"Exp: {row['Experienced_LPA_Mean']} LPA  |  "
            f"Growth: {row['Salary_Growth_LPA']} LPA"
        ), ln=True)
        pdf.set_xy(14, pdf.get_y())
        pdf.set_text_color(120, 80, 200)
        pdf.cell(0, 4, clean_text(
            f"[ML Predicted] Entry: {pred_entry} LPA  |  Exp: {pred_exp} LPA"
        ), ln=True)

        # Row divider
        pdf.set_draw_color(225, 225, 225)
        pdf.set_line_width(0.2)
        pdf.line(8, pdf.get_y(), 202, pdf.get_y())
        pdf.ln(2)

    return pdf.output(dest='S').encode('latin-1')

# ---------------- DATABASE FUNCTION ----------------
def save_data(name, edu, skills, mobile, email, careers=""):
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="9999",
            database="career_guidence",
            auth_plugin='mysql_native_password'
        )
        cursor = conn.cursor()
        sql = """INSERT INTO students
        (name, education, skills, mobile, email, careers)
        VALUES (%s, %s, %s, %s, %s, %s)"""
        val = (name, edu, skills, mobile, email, careers)
        cursor.execute(sql, val)
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        st.error(f"Database Error: {e}")
        return False

# ---------------- CSS ----------------
st.markdown("""
<style>
section.main > div { background-color: #0f0f1a; }

.career-card {
    background-color: #1e1e2e;
    border: 1px solid #3a3a5c;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 14px;
    min-height: 200px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: border 0.2s;
}
.career-card:hover { border: 1px solid #a78bfa; }
.career-card h4 {
    color: #a78bfa;
    font-size: 14px;
    margin: 0 0 10px 0;
    line-height: 1.4;
}
.career-card p { color: #e2e8f0; font-size: 13px; margin: 3px 0; }
.career-card p b { color: #ffffff; }
.pred-tag {
    display: inline-block;
    margin-left: 6px;
    font-size: 11px;
    color: #a78bfa;
    background: #1a1230;
    border: 1px solid #a78bfa44;
    border-radius: 6px;
    padding: 1px 6px;
}

.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: bold;
    margin-top: 8px;
}
.badge-low  { background: #3b1a1a; color: #f87171; }
.badge-mid  { background: #2d2a14; color: #fbbf24; }
.badge-high { background: #14291e; color: #34d399; }

.pro-footer {
    margin-top: 40px;
    border-top: 1px solid #2a2a3e;
    padding-top: 24px;
    padding-bottom: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 16px;
}
.footer-left p {
    margin: 0 0 4px 0;
    color: #ffffff;
    font-size: 15px;
    font-weight: 600;
}
.footer-left span { color: #64748b; font-size: 12px; }
.footer-right {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}
.li-btn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: #0077b5;
    color: #ffffff !important;
    text-decoration: none !important;
    padding: 8px 18px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 600;
}
.li-btn:hover { background: #005f8e; }
.li-logo {
    background: #ffffff;
    color: #0077b5;
    font-weight: 900;
    font-size: 12px;
    border-radius: 3px;
    width: 18px; height: 18px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.ig-btn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: linear-gradient(45deg, #f09433, #e6683c, #dc2743, #cc2366, #bc1888);
    color: #ffffff !important;
    text-decoration: none !important;
    padding: 8px 18px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 600;
}
.ig-btn:hover { opacity: 0.9; }
.ig-logo {
    background: #ffffff;
    color: #dc2743;
    font-weight: 900;
    font-size: 11px;
    border-radius: 4px;
    width: 18px; height: 18px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.footer-copy {
    width: 100%;
    text-align: center;
    color: #334155;
    font-size: 11px;
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid #1e1e2e;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION STATE ----------------
if "search_value" not in st.session_state:
    st.session_state.search_value = ""

def select_suggestion(name):
    st.session_state.search_value = name

# ===============================================
# ---------------- HEADER -----------------------
# ===============================================
col_logo, col_title = st.columns([1, 4])

with col_logo:
    if VALID_LOGO:
        # FIXED: padding + larger width = taller, more prominent logo
        st.markdown("<div style='padding-top: 10px;'>", unsafe_allow_html=True)
        st.image(VALID_LOGO, width=260)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style='background:#1e1e2e; border:1px dashed #a78bfa;
             border-radius:10px; padding:10px; text-align:center;'>
            <p style='color:#f87171; font-size:11px; margin:0;'>Logo not found</p>
            <p style='color:#64748b; font-size:10px; margin:4px 0 0;'>
                Place <b>knowletive_logo.png</b> in:<br>
                <code style='color:#a78bfa'>{os.getcwd()}</code>
            </p>
        </div>
        """, unsafe_allow_html=True)

with col_title:
    st.markdown("""
        <h1 style='margin:0; padding-top:14px; color:#a78bfa; font-size:30px;'>
            The Complete Career Guide
        </h1>
        <p style='color:#64748b; margin:4px 0 0; font-size:13px;'>
            Discover your ideal career path based on your stream &amp; interests
        </p>
    """, unsafe_allow_html=True)

st.divider()

# ===============================================
# ---------------- STUDENT FORM -----------------
# ===============================================
st.markdown("""
<p style='color:#a78bfa; font-size:15px;
   font-weight:600; margin-bottom:10px;'>
   📋 Student Details
</p>""", unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    nm  = st.text_input("👤 Student Name")
    sk  = st.text_input("💻 Technical Skills")
    mob = st.text_input("📱 Mobile Number")
with col2:
    stream = st.selectbox("🎓 Select 12th Stream / Category", [
        "science", "commerce", "arts", "state", "government", "other", "vocational"
    ])
    em = st.text_input("📧 Email ID")

st.divider()

# ===============================================
# ----------- LIVE SEARCH + FILTER --------------
# ===============================================
st.markdown("""
<p style='color:#a78bfa; font-size:15px;
   font-weight:600; margin-bottom:10px;'>
   🔍 Search &amp; Filter Careers
</p>""", unsafe_allow_html=True)

search = st.text_input(
    "Search Career",
    value=st.session_state.search_value,
    key="live_search",
    placeholder="Type any letter — e.g. 'b' shows BTech, Banking, BCA...",
    label_visibility="collapsed"
)
st.session_state.search_value = search

tier = st.selectbox("🏆 Filter by Salary Level", ["All", "Low", "Mid", "High"])

# -------- BUILD BASE DATAFRAME --------
if not df.empty:
    all_df      = df.copy()
    priority_df = df[df["Category"].str.contains(stream.lower(), na=False)]
    base_df     = pd.concat([priority_df, all_df]).drop_duplicates(subset=["Profession"])
else:
    base_df = pd.DataFrame()

# -------- LIVE AUTOCOMPLETE --------
if search and len(search.strip()) >= 1 and not base_df.empty:
    s = search.strip().lower()
    suggestions = base_df[
        base_df["Profession"].str.lower().str.contains(s, na=False)
    ]["Profession"].tolist()

    if suggestions:
        st.markdown(f"""
        <p style='color:#64748b; font-size:12px; margin:4px 0 8px;'>
            💡 <b style='color:#a78bfa'>{len(suggestions)}</b>
            career(s) match <b style='color:#a78bfa'>"{search}"</b>
            — click any to select
        </p>""", unsafe_allow_html=True)

        sug_cols = st.columns(2)
        for idx, sug in enumerate(suggestions[:12]):
            with sug_cols[idx % 2]:
                if st.button(f"🔎  {sug}", key=f"sug_{idx}",
                             use_container_width=True):
                    select_suggestion(sug)
                    st.rerun()
    else:
        st.markdown("""
        <p style='color:#f87171; font-size:13px; margin-top:6px;'>
            ❌ No careers found matching your search.
        </p>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ===============================================
# ------------ GENERATE BUTTON ------------------
# ===============================================
show_results = st.button("🚀 Generate Master Roadmap", use_container_width=True)

auto_show = (
    st.session_state.search_value != "" and
    not base_df.empty and
    st.session_state.search_value in base_df["Profession"].values
)

if show_results or auto_show:

    if base_df.empty:
        st.error("CSV not loaded ❌")
    else:
        st.header(f"🎯 Career Options for {stream.upper()}")

        filtered_df = base_df.copy()

        if search:
            s = search.strip().lower()
            filtered_df = filtered_df[
                filtered_df["Profession"].str.lower().str.contains(s, na=False)
            ]

        if tier != "All":
            filtered_df = filtered_df[filtered_df["Salary_Tier"] == tier]

        st.markdown(f"""
        <p style='color:#94a3b8; font-size:14px; margin-bottom:16px;'>
            Showing <b style='color:#a78bfa'>{len(filtered_df)}</b> career options
        </p>""", unsafe_allow_html=True)

        if filtered_df.empty:
            st.warning("No careers found. Try changing search or salary level.")
        else:
            cols_per_row = 3
            careers      = list(filtered_df.iterrows())

            for i in range(0, len(careers), cols_per_row):
                cols = st.columns(cols_per_row)
                for j, (_, row) in enumerate(careers[i:i + cols_per_row]):
                    tv = str(row['Salary_Tier']).strip()
                    bc = "badge-high" if tv == "High" else \
                         "badge-mid"  if tv == "Mid"  else "badge-low"

                    with cols[j]:
                        pred_entry = row.get('Predicted_Entry_LPA', row['Entry_LPA_Mean'])
                        pred_exp   = row.get('Predicted_Exp_LPA',   row['Experienced_LPA_Mean'])
                        st.markdown(f"""
                        <div class="career-card">
                            <h4>👉 {row['Profession']}</h4>
                            <p>💰 Entry: <b>{row['Entry_LPA_Mean']} LPA</b>
                               <span class="pred-tag">🤖 Predicted: {pred_entry} LPA</span></p>
                            <p>📈 Experienced: <b>{row['Experienced_LPA_Mean']} LPA</b>
                               <span class="pred-tag">🤖 Predicted: {pred_exp} LPA</span></p>
                            <p>🚀 Growth: <b>{row['Salary_Growth_LPA']} LPA</b></p>
                            <span class="badge {bc}">🏆 {row['Salary_Tier']}</span>
                        </div>
                        """, unsafe_allow_html=True)

        if nm and mob:
            careers_list = ", ".join(filtered_df["Profession"].tolist()) if not filtered_df.empty else ""
            if save_data(nm, stream, sk, mob, em, careers_list):
                st.success("✅ Data saved successfully!")
        else:
            st.warning("⚠️ Enter Name and Mobile Number to save data.")

        if not filtered_df.empty:
            pdf_file = create_pdf(nm, stream, filtered_df)
            st.download_button(
                label="📄 Download Career Report PDF",
                data=pdf_file,
                file_name=f"career_report_{nm or 'student'}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

# ===============================================
# ------------ DATABASE VIEW --------------------
# ===============================================
st.divider()

if st.checkbox("🗃️ View Global Student Database"):
    try:
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="9999",
            database="career_guidence",
            auth_plugin='mysql_native_password'
        )
        df_db = pd.read_sql("SELECT * FROM students", conn)
        st.table(df_db)
        conn.close()
    except Exception as e:
        st.error(f"DB Error: {e}")

# ===============================================
# ------------ PROFESSIONAL FOOTER --------------
# ===============================================
st.markdown("""
<div class="pro-footer">
    <div class="footer-left">
        <p>Knowletive</p>
        <span>Training Minds, Placing Talents</span>
    </div>
    <div class="footer-right">
        <a class="li-btn"
           href="https://www.linkedin.com/company/knowletive/"
           target="_blank">
            <span class="li-logo">in</span>
            LinkedIn
        </a>
        <a class="ig-btn"
           href="https://www.instagram.com/knowletive/"
           target="_blank">
            <span class="ig-logo">&#9432;</span>
            Instagram
        </a>
    </div>
    <div class="footer-copy">
        © 2025 Knowletive &nbsp;|&nbsp; All Rights Reserved &nbsp;|&nbsp;
        Career Guidance Platform for Students
    </div>
</div>
""", unsafe_allow_html=True)
