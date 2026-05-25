from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import os, uuid, json

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
DATA_FOLDER   = "dashdata"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER,   exist_ok=True)

COLORS = ["#2563eb","#16a34a","#dc2626","#d97706","#7c3aed","#0891b2","#be185d","#059669"]

def is_date_col(series):
    """Strictly check if a column is actually a date column."""
    sample = series.dropna().head(10).astype(str).tolist()
    parsed = 0
    for val in sample:
        # Must look like a date: contains - or / and has numbers
        if not any(c in val for c in ['-', '/', ' ']):
            return False
        try:
            pd.to_datetime(val, infer_datetime_format=True)
            parsed += 1
        except:
            return False
    return parsed >= min(3, len(sample))

def detect_columns(df):
    date_cols = []
    cat_cols  = []
    for c in df.columns:
        if df[c].dtype == "object":
            if is_date_col(df[c]):
                date_cols.append(c)
            else:
                cat_cols.append(c)
    num_cols = df.select_dtypes(include="number").columns.tolist()
    return date_cols, num_cols, cat_cols

def generate_charts(df):
    date_cols, num_cols, cat_cols = detect_columns(df)
    charts, kpis = [], []

    # KPIs
    for col in num_cols[:5]:
        kpis.append({
            "label": col.replace("_"," ").title(),
            "value": f"{df[col].sum():,.0f}",
            "avg"  : f"Avg: {df[col].mean():,.1f}",
            "min"  : f"Min: {df[col].min():,.0f}",
            "max"  : f"Max: {df[col].max():,.0f}",
        })

    # Line trend
    if date_cols and num_cols:
        dc, nc = date_cols[0], num_cols[0]
        df[dc] = pd.to_datetime(df[dc], infer_datetime_format=True, errors='coerce')
        df = df.dropna(subset=[dc])
        trend = df.groupby(dc)[nc].sum().reset_index()
        charts.append({
            "type": "line", "wide": True,
            "title": f"📈 {nc.replace('_',' ').title()} Trend",
            "labels": [str(d)[:10] for d in trend[dc]],
            "values": trend[nc].tolist(),
            "label": nc,
        })

        # Forecast
        if len(trend) >= 4:
            try:
                fit = ExponentialSmoothing(trend[nc], trend="add", seasonal=None).fit()
                fc  = fit.forecast(6).tolist()
                last   = trend[dc].max()
                fdates = pd.date_range(start=last, periods=7, freq="MS")[1:]
                actual   = trend[nc].tolist() + [None]*6
                forecast = [None]*len(trend) + fc
                charts.append({
                    "type": "forecast", "wide": True,
                    "title": "🔮 6-Period Forecast",
                    "labels": [str(d)[:10] for d in list(trend[dc]) + list(fdates)],
                    "actual": actual, "forecast": forecast,
                })
            except: pass

    # Bar
    if cat_cols and num_cols:
        cc, nc = cat_cols[0], num_cols[0]
        grp = df.groupby(cc)[nc].sum().reset_index().sort_values(nc, ascending=False).head(10)
        charts.append({
            "type": "bar", "wide": False,
            "title": f"📊 {nc.replace('_',' ').title()} by {cc.replace('_',' ').title()}",
            "labels": grp[cc].astype(str).tolist(),
            "values": grp[nc].tolist(), "label": nc,
        })

        # Doughnut
        grp2 = df.groupby(cc)[nc].sum().reset_index().head(7)
        charts.append({
            "type": "doughnut", "wide": False,
            "title": f"🥧 {cc.replace('_',' ').title()} Distribution",
            "labels": grp2[cc].astype(str).tolist(),
            "values": grp2[nc].tolist(),
        })

        # Horizontal bar
        grp3 = df.groupby(cc)[nc].sum().reset_index().sort_values(nc).head(10)
        charts.append({
            "type": "hbar", "wide": False,
            "title": f"🏆 {nc.replace('_',' ').title()} Ranking",
            "labels": grp3[cc].astype(str).tolist(),
            "values": grp3[nc].tolist(), "label": nc,
        })

    # Heatmap
    if len(num_cols) >= 3:
        corr = df[num_cols].corr().round(2)
        charts.append({
            "type": "heatmap", "wide": False,
            "title": "🔗 Correlation Heatmap",
            "labels": num_cols,
            "matrix": corr.values.tolist(),
        })

    # Grouped bar
    if len(cat_cols) >= 2 and num_cols:
        try:
            cc1, cc2, nc = cat_cols[0], cat_cols[1], num_cols[0]
            pivot = df.pivot_table(values=nc, index=cc1, columns=cc2, aggfunc="sum").fillna(0)
            datasets = [{"label": str(col), "data": pivot[col].tolist()} for col in pivot.columns]
            charts.append({
                "type": "grouped", "wide": True,
                "title": f"📦 {cc1.replace('_',' ').title()} × {cc2.replace('_',' ').title()}",
                "labels": [str(x) for x in pivot.index.tolist()],
                "datasets": datasets,
            })
        except: pass

    return kpis, charts

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("dataset")
    if not file or file.filename == "":
        return redirect(url_for("index"))
    ext  = file.filename.rsplit(".", 1)[-1].lower()
    sid  = str(uuid.uuid4())[:8]
    path = os.path.join(UPLOAD_FOLDER, f"{sid}.{ext}")
    file.save(path)
    try:
        df = pd.read_csv(path) if ext == "csv" else pd.read_excel(path)
        df.dropna(how="all", inplace=True)
        kpis, charts = generate_charts(df)
        data = {
            "kpis": kpis, "charts": charts,
            "rows": int(df.shape[0]), "cols": int(df.shape[1]),
            "columns": df.columns.tolist(), "filename": file.filename
        }
        with open(os.path.join(DATA_FOLDER, f"{sid}.json"), "w") as f:
            json.dump(data, f, default=str)
        return redirect(url_for("dashboard", sid=sid))
    except Exception as e:
        return f"<h2 style='font-family:sans-serif;padding:40px;color:#ef4444'>❌ Error: {e}</h2><a href='/'>← Go back</a>"

@app.route("/dashboard/<sid>")
def dashboard(sid):
    try:
        with open(os.path.join(DATA_FOLDER, f"{sid}.json")) as f:
            data = json.load(f)
        return render_template("dashboard.html", **data)
    except:
        return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True)
