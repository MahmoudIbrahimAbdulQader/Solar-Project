"""
دكتور محطة الطاقة الشمسية - Streamlit
ضع بجانب هذا الملف: solar_best.joblib وملفات F0M.csv ... F7M.csv (أو داخل فولدر بجانبه)
التشغيل:  streamlit run app.py --theme.base dark
"""
import base64
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Solar Doctor", page_icon="☀️", layout="wide")

# ------------------------------------------------------------------ معلومات الأعطال
# الاسم العربي، الجزء المصاب، اللون، الشرح، التوصية
INFO = {
    0: ("المحطة سليمة", None, "#22c55e", "كل المؤشرات تعمل بشكل طبيعي.", "استمر في المراقبة الدورية."),
    1: ("عطل في الإنفرتر", "inverter", "#ef4444", "خلل في أحد المفاتيح الإلكترونية (IGBT).", "افصل الإنفرتر وافحص مفاتيح القدرة فوراً."),
    2: ("عطل في حساس الجهد", "sensor", "#a855f7", "حساس يعطي قراءة غير صحيحة.", "افحص ومعاير حساس الجهد."),
    3: ("اضطراب في الشبكة", "grid", "#f97316", "تذبذب في جهد شبكة الكهرباء.", "راجع إعدادات الحماية وراقب جهد الشبكة."),
    4: ("تظليل جزئي", "panels", "#eab308", "ظل أو اتساخ على جزء من الألواح.", "نظف الألواح وابحث عن مصدر الظل."),
    5: ("دائرة مفتوحة", "panels", "#f43f5e", "جزء من مصفوفة الألواح مفصول.", "افحص الكابلات والفيوزات والتوصيلات."),
    6: ("خلل في كسب المتحكم", "boost", "#ec4899", "إعداد Gain لمتحكم المحول غير سليم.", "راجع إعدادات متحكم PI."),
    7: ("خلل في زمن المتحكم", "boost", "#06b6d4", "الثابت الزمني لمتحكم المحول متغير.", "راجع الثابت الزمني لمتحكم PI."),
}
SENSORS = ["Ipv", "Vpv", "Vdc", "ia", "ib", "ic", "va", "vb", "vc", "Iabc", "If", "Vabc", "Vf"]
AC = ["ia", "ib", "ic", "va", "vb", "vc"]

# ------------------------------------------------------------------ التصميم
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;700;900&display=swap');
.stApp {background: radial-gradient(circle at 85% 0%, #3b2506 0%, #0b1020 38%, #060914 100%);}
.stMarkdown, .hero, .card, h1, h2, h3, label, button p {font-family:'Cairo', sans-serif;}
.stMarkdown, .hero, .card {direction: rtl;}
.hero {padding:22px 30px; border-radius:22px; margin-bottom:18px;
       background:linear-gradient(110deg,#f59e0b,#ea580c 45%,#7c3aed);
       box-shadow:0 10px 45px rgba(245,158,11,.35);}
.hero h1 {color:white; margin:0; font-weight:900; font-size:2.3rem;}
.hero p {color:#fff7ed; margin:4px 0 0; font-size:1.05rem;}
.card {border-radius:18px; padding:16px 20px; background:rgba(255,255,255,.05);
       border:1px solid rgba(255,255,255,.10); min-height:112px;}
.card small {color:#94a3b8;} .card b {display:block; font-size:1.7rem; font-weight:900;}
.alert {direction:rtl; font-family:'Cairo'; border-radius:16px; padding:16px 22px; margin:8px 0 14px;
        border-right:8px solid; font-size:1.1rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>☀️ دكتور محطة الطاقة الشمسية</h1>'
            '<p>نظام ذكي يشخّص أعطال المحطة من إشاراتها الكهربية، ويحدد الجزء المصاب</p></div>',
            unsafe_allow_html=True)


# ------------------------------------------------------------------ الموديل والبيانات
@st.cache_resource
def load_bundle():
    return joblib.load(HERE / "solar_best.joblib")


def clean(data):
    correct = {c.lower(): c for c in ["Time"] + SENSORS}
    data.columns = [correct.get(c.strip().lower(), c.strip()) for c in data.columns]
    missing = [c for c in ["Time"] + SENSORS if c not in data.columns]
    if missing:
        raise ValueError(f"أعمدة ناقصة: {missing}")
    data = data[["Time"] + SENSORS].apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    return data.drop_duplicates("Time").sort_values("Time").reset_index(drop=True)


# نفس دالة النوت بوك بالظبط
def make_features(data, window):
    count = len(data) // window
    data = data.iloc[:count * window]
    group = np.arange(len(data)) // window
    g = data[SENSORS].groupby(group)
    stats = {"mean": g.mean(), "std": g.std(), "min": g.min(), "max": g.max(),
             "rms": np.sqrt((data[SENSORS] ** 2).groupby(group).mean()),
             "jump": data[SENSORS].diff().abs().groupby(group).mean()}
    X = pd.concat([v.add_suffix("_" + k) for k, v in stats.items()], axis=1)
    extra = {}
    for s in AC:
        wave = data[s].to_numpy().reshape(count, window)
        spectrum = np.abs(np.fft.rfft(wave, axis=1)) * 2 / window
        extra[s + "_h1"] = spectrum[:, 1]
        extra[s + "_thd"] = np.sqrt((spectrum[:, 2:40] ** 2).sum(axis=1)) / (spectrum[:, 1] + 1e-6)
    extra["PV_power"] = X["Vpv_mean"] * X["Ipv_mean"]
    for kind in ["i", "v"]:
        p = X[[f"{kind}a_rms", f"{kind}b_rms", f"{kind}c_rms"]]
        extra[f"{kind}_imbalance"] = (p.max(axis=1) - p.min(axis=1)) / (p.mean(axis=1) + 1e-6)
    return pd.concat([X, pd.DataFrame(extra, index=X.index)], axis=1)


def add_context(X, k):
    if k == 1:
        return X
    roll = X.rolling(k, min_periods=1)
    return pd.concat([X, roll.mean().add_suffix(f"_avg{k}"),
                      roll.std().fillna(0).add_suffix(f"_var{k}")], axis=1)


@st.cache_data(show_spinner="جاري تحليل الإشارات...")
def analyse(source):
    """يرجع: احتمالات كل نافذة + الإشارات + الملخص + الحقيقة (لو الملف فيه State)"""
    bundle = load_bundle()
    window = bundle["window"]
    full = pd.read_csv(source, float_precision="round_trip")
    # ملف مدموج: كل تسجيل بيتحلل لوحده عشان الزمن بيتكرر بينهم
    if "Recording" in full.columns:
        groups = [g for _, g in full.groupby("Recording", sort=False)]
    elif "State" in full.columns:
        groups = [g for _, g in full.groupby("State", sort=False)]
    else:
        groups = [full]
    probas, waves, summaries, truths = [], [], [], []
    for group in groups:
        group = group.copy()
        state = group.drop_duplicates("Time").set_index("Time")["State"] if "State" in group.columns else None
        data = clean(group)
        if len(data) < window:
            continue
        X = add_context(make_features(data, window), bundle["k"])
        probas.append(pd.DataFrame(bundle["model"].predict_proba(X[bundle["columns"]]),
                                   columns=bundle["model"].classes_))
        waves.append(data[SENSORS].iloc[:len(X) * window:max(window // 40, 1)])
        summaries.append(X[["Ipv_mean", "Vpv_mean", "Vdc_mean", "PV_power"]])
        if state is not None:
            last_rows = data["Time"].iloc[window - 1:len(X) * window:window]
            truths.append(state.loc[last_rows].to_numpy().astype(int))
    if not probas:
        raise ValueError("الملف أقصر من نافذة واحدة")
    join = lambda parts: pd.concat(parts, ignore_index=True)
    return join(probas), join(waves), join(summaries), np.concatenate(truths) if truths else None


def find_file(number):
    found = sorted(HERE.rglob(f"F{number}M.csv*"))   # يقرا العادي والمضغوط .gz
    return str(found[0]) if found else None


# مكان كل نافذة: هل الموديل شافها في التدريب؟ والحقيقة المفترضة إيه؟
def truth_and_unseen(number, n):
    pos = np.arange(n) / n
    if number == 0:
        return np.zeros(n, int), pos >= 0.71
    truth = np.where(pos < 0.40, 0, np.where(pos >= 0.60, number, -1))   # -1 = منطقة انتقال
    unseen = ((pos >= 0.29) & (pos < 0.40)) | (pos >= 0.89)
    return truth, unseen


# ------------------------------------------------------------------ الرسومات
def plant_svg(bad, color):
    def box(x, key, icon, title):
        hit = bad == key
        stroke = color if hit else "#22c55e"
        pulse = f'<rect x="{x}" y="60" width="150" height="130" rx="22" class="pulse" stroke="{color}"/>' if hit else ""
        return (f'{pulse}<rect x="{x}" y="60" width="150" height="130" rx="22" fill="{color if hit else "#0f2a1d"}" '
                f'fill-opacity="{0.35 if hit else 0.9}" stroke="{stroke}" stroke-width="3"/>'
                f'<text x="{x+75}" y="125" font-size="48" text-anchor="middle">{icon}</text>'
                f'<text x="{x+75}" y="170" font-size="18" fill="white" text-anchor="middle">{title}</text>')

    wires = "".join(f'<line x1="{x}" y1="125" x2="{x+90}" y2="125" class="flow"/>' for x in (170, 410, 650))
    sensor = color if bad == "sensor" else "#22c55e"
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 270">
<style>
text{{font-family:Arial,sans-serif}}
.flow{{stroke:#fbbf24;stroke-width:7;stroke-dasharray:12 12;animation:move .8s linear infinite}}
.pulse{{fill:none;stroke-width:4;transform-origin:center;transform-box:fill-box;animation:p 1.1s ease-out infinite}}
@keyframes move{{to{{stroke-dashoffset:-24}}}}
@keyframes p{{from{{opacity:1;transform:scale(1)}}to{{opacity:0;transform:scale(1.28)}}}}
</style>
{wires}
{box(20, "panels", "☀️", "الألواح")}
{box(260, "boost", "⚡", "محول Boost")}
{box(500, "inverter", "🔁", "الإنفرتر")}
{box(740, "grid", "🏙️", "الشبكة")}
<line x1="695" y1="125" x2="695" y2="222" stroke="{sensor}" stroke-width="3"/>
<circle cx="695" cy="236" r="24" fill="#0b1020" stroke="{sensor}" stroke-width="{6 if bad == "sensor" else 3}"/>
<text x="695" y="245" font-size="24" text-anchor="middle">📟</text>
<text x="660" y="242" font-size="16" fill="white" text-anchor="end">حساس الجهد</text>
</svg>'''
    return f'<img style="width:100%" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'


def style(fig, height):
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,.03)",
                      legend=dict(orientation="h"))
    return fig


def gauge(value, color):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value * 100,
                                 number={"suffix": "%", "valueformat": ".1f"},
                                 title={"text": "ثقة الموديل"},
                                 gauge={"axis": {"range": [0, 100]}, "bar": {"color": color}}))
    fig = style(fig, 250)
    fig.update_layout(margin=dict(l=35, r=35, t=60, b=10))
    return fig


def probability_bars(row):
    fig = go.Figure(go.Bar(x=row.values * 100, y=[INFO[c][0] for c in row.index], orientation="h",
                           marker_color=[INFO[c][2] for c in row.index]))
    fig.update_xaxes(range=[0, 100], title="%")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="احتمال كل حالة")
    return style(fig, 300)


def wave_chart(waves, columns, index, n, title, width=6):
    per = len(waves) // n
    lo, hi = max(index - width, 0), min(index + 1, n)
    part = waves.iloc[lo * per:hi * per]
    t = np.linspace(lo * 0.02, hi * 0.02, len(part))
    fig = go.Figure([go.Scatter(x=t, y=part[c], name=c, mode="lines") for c in columns])
    fig.update_layout(title=title)
    fig.update_xaxes(title="الزمن (ثانية)")
    return style(fig, 270)


def card(column, label, value, color="#f8fafc"):
    column.markdown(f'<div class="card"><small>{label}</small><b style="color:{color}">{value}</b></div>',
                    unsafe_allow_html=True)


# ------------------------------------------------------------------ التشغيل
if not (HERE / "solar_best.joblib").exists():
    st.error("ملف solar_best.joblib غير موجود بجانب app.py. شغّل النوت بوك أولاً.")
    st.stop()
bundle = load_bundle()

files = {i: find_file(i) for i in INFO}
available = [i for i, f in files.items() if f]
modes = ["📂 ارفع ملفك", "🧠 كيف يعمل؟"]
if available:   # الوضعين دول محتاجين ملفات التسجيلات
    modes = ["🖥️ غرفة التحكم", "🎯 تحدّى الموديل"] + modes
page = st.sidebar.radio("اختر الوضع", modes)


def reset_position():
    st.session_state.pos = 0
    st.session_state.play = False


def jump_to(value):
    st.session_state.pos = int(value)
    st.session_state.play = False


def dashboard(source, number=None, key="main"):
    try:
        proba, waves, summary, file_truth = analyse(source)
    except Exception as error:
        st.error(f"تعذر قراءة الملف: {error}")
        return
    n = len(proba)
    st.session_state.setdefault("pos", 0)
    st.session_state.setdefault("play", False)
    st.session_state.pos = min(st.session_state.pos, n - 1)
    predicted = proba.idxmax(axis=1).to_numpy()
    truth, unseen = truth_and_unseen(number, n) if number is not None else (file_truth, None)

    c1, c2, c3 = st.columns([1, 1, 2])
    playing = c1.toggle("▶️ تشغيل مباشر", key="play")
    speed = c2.select_slider("السرعة", [1, 3, 8, 15], value=3, key=f"speed_{key}")
    if number is not None:
        b1, b2 = c3.columns(2)
        b1.button("⚠️ اقفز لما بعد العطل", on_click=jump_to, args=(n * 0.65,))
        b2.button("🔒 بيانات لم يتدرب عليها", on_click=jump_to, args=(n * 0.90,))

    @st.fragment(run_every=0.6 if playing else None)
    def live():
        if st.session_state.play:
            st.session_state.pos = min(st.session_state.pos + speed, n - 1)
        i = st.slider("الخط الزمني (كل خطوة = 20 مللي ثانية)", 0, n - 1, key="pos")
        row = proba.iloc[i]
        label = int(row.idxmax())
        name, bad, color, explain, advice = INFO[label]

        a, b, c, d = st.columns(4)
        card(a, "حالة المحطة", name, color)
        card(b, "الزمن", f"{i * 0.02:.2f} ث")
        card(c, "قدرة الألواح", f"\u200e{summary.PV_power[i]:.1f} W\u200e", "#fbbf24")
        card(d, "جهد الربط DC", f"\u200e{summary.Vdc_mean[i]:.1f} V", "#38bdf8")

        st.markdown(plant_svg(bad, color), unsafe_allow_html=True)
        icon = "✅" if label == 0 else "🚨"
        st.markdown(f'<div class="alert" style="background:{color}22;border-color:{color}">'
                    f'{icon} <b>{name}</b> — {explain}<br>🛠️ <b>التوصية:</b> {advice}</div>',
                    unsafe_allow_html=True)

        if truth is not None:
            actual = "منطقة انتقال" if truth[i] == -1 else INFO[truth[i]][0]
            note = ""
            if unseen is not None:
                note = "  |  " + ("🔒 لم يتدرب عليها" if unseen[i] else "📚 من نطاق التدريب أو الفاصل")
            st.caption(f"الحالة المفترضة: {actual}{note}")

        left, right = st.columns([1, 2])
        left.plotly_chart(gauge(row.max(), color), key=f"g_{key}")
        right.plotly_chart(probability_bars(row), key=f"p_{key}")
        w1, w2 = st.columns(2)
        w1.plotly_chart(wave_chart(waves, ["ia", "ib", "ic"], i, n, "تيارات الأوجه الثلاثة"), key=f"i_{key}")
        w2.plotly_chart(wave_chart(waves, ["va", "vb", "vc"], i, n, "جهود الأوجه الثلاثة"), key=f"v_{key}")

    live()

    if number is None and file_truth is not None:
        st.subheader("🏁 نتيجة الاختبار على الملف")
        a, b, c = st.columns(3)
        card(a, "الدقة على هذا الملف", f"\u200e{(predicted == file_truth).mean():.2%}", "#22c55e")
        card(b, "عدد النوافذ", n)
        card(c, "عدد الأخطاء", int((predicted != file_truth).sum()), "#f97316")
        matrix = pd.crosstab(pd.Categorical(file_truth, categories=list(INFO)),
                             pd.Categorical(predicted, categories=list(INFO)), dropna=False)
        labels = [INFO[c][0] for c in INFO]
        heat = go.Figure(go.Heatmap(z=matrix.values, x=labels, y=labels, colorscale="Blues",
                                    text=matrix.values, texttemplate="%{text}"))
        heat.update_layout(title="Confusion Matrix (الصفوف: الحقيقة، الأعمدة: التشخيص)")
        heat.update_yaxes(autorange="reversed")
        st.plotly_chart(style(heat, 520), key=f"cm_{key}")

    st.subheader("📈 سجل التشخيص على كامل التسجيل")
    fig = go.Figure(go.Scatter(x=np.arange(n) * 0.02, y=[INFO[p][0] for p in predicted], mode="markers",
                               marker=dict(color=[INFO[p][2] for p in predicted], size=6)))
    fig.update_xaxes(title="الزمن (ثانية)")
    st.plotly_chart(style(fig, 320), key=f"log_{key}")
    report = pd.DataFrame({"time_s": np.arange(n) * 0.02, "diagnosis": [INFO[p][0] for p in predicted],
                           "confidence": proba.max(axis=1).round(4)})
    st.download_button("⬇️ تحميل تقرير التشخيص", report.to_csv(index=False).encode("utf-8-sig"),
                       "diagnosis_report.csv", "text/csv", key=f"d_{key}")


if page == "🖥️ غرفة التحكم":
    if not available:
        st.warning("لم أجد ملفات F0M.csv ... F7M.csv بجانب التطبيق. استخدم وضع «ارفع ملفك».")
        st.stop()
    number = st.sidebar.selectbox("🎬 سيناريو التجربة", available,
                                  format_func=lambda i: f"F{i}M — {INFO[i][0]}", on_change=reset_position)
    dashboard(files[number], number)

elif page == "📂 ارفع ملفك":
    st.markdown("ارفع ملف CSV خام فيه: `Time` و " + "، ".join(SENSORS))
    sample = next(HERE.glob("test_*.csv.gz"), None)   # ملف اختبار مرفوع مع المشروع
    if sample and st.toggle("🧪 استخدم ملف الاختبار الجاهز", on_change=reset_position):
        dashboard(str(sample), key="sample")
    else:
        upload = st.file_uploader("ملف الإشارات", type="csv", on_change=reset_position)
        if upload:
            dashboard(upload, key="upload")

elif page == "🎯 تحدّى الموديل":
    st.markdown("### هل تستطيع تشخيص العطل أسرع من الموديل؟\nهنعرض لك إشارات من جزء **لم يتدرب عليه الموديل**.")
    if not available:
        st.warning("هذا الوضع يحتاج ملفات التسجيلات.")
        st.stop()
    st.session_state.setdefault("score", {"you": 0, "model": 0, "rounds": 0})

    def new_round():
        number = random.choice(available)
        n = len(analyse(files[number])[0])
        truth, unseen = truth_and_unseen(number, n)
        index = random.choice(np.where(unseen & (truth >= 0))[0].tolist())
        st.session_state.round = (number, int(index))
        st.session_state.answered = False

    st.button("🎲 حالة جديدة", on_click=new_round, type="primary")
    if "round" in st.session_state:
        number, index = st.session_state.round
        proba, waves, summary, _ = analyse(files[number])
        truth = int(truth_and_unseen(number, len(proba))[0][index])
        a, b = st.columns(2)
        card(a, "قدرة الألواح", f"\u200e{summary.PV_power[index]:.1f} W", "#fbbf24")
        card(b, "جهد الربط DC", f"\u200e{summary.Vdc_mean[index]:.1f} V", "#38bdf8")
        for columns, title in [(["ia", "ib", "ic"], "التيارات"), (["va", "vb", "vc"], "الجهود"), (["Ipv"], "تيار الألواح")]:
            st.plotly_chart(wave_chart(waves, columns, index, len(proba), title, width=10), key=title)

        guess = st.selectbox("تشخيصك:", list(INFO), format_func=lambda i: INFO[i][0])
        if st.button("✅ تأكيد الإجابة", disabled=st.session_state.answered):
            st.session_state.answered = True
            model_guess = int(proba.iloc[index].idxmax())
            s = st.session_state.score
            s["rounds"] += 1
            s["you"] += guess == truth
            s["model"] += model_guess == truth
            st.session_state.result = (model_guess, truth, guess)
            st.rerun()
        if st.session_state.answered:
            model_guess, truth, guess = st.session_state.result
            st.markdown(f"**الإجابة الصحيحة:** {INFO[truth][0]}  \n**الموديل قال:** {INFO[model_guess][0]}  \n"
                        f"**أنت قلت:** {INFO[guess][0]}")
            st.markdown(plant_svg(INFO[truth][1], INFO[truth][2]), unsafe_allow_html=True)
    s = st.session_state.score
    a, b, c = st.columns(3)
    card(a, "عدد الجولات", s["rounds"])
    card(b, "نقاطك", s["you"], "#38bdf8")
    card(c, "نقاط الموديل", s["model"], "#fbbf24")

else:
    st.markdown("""
### رحلة الإشارة من المحطة إلى التشخيص
1. **القراءة:** 13 إشارة كهربية من المحطة
2. **التقسيم:** كل 20 مللي ثانية (دورة كهربية) = نافذة
3. **الفيتشرز:** إحصائيات + تحليل ترددي (FFT / THD) + القدرة وعدم الاتزان
4. **الذاكرة:** الموديل يرى أيضاً ملخص النوافذ السابقة
5. **التصويت:** Extra Trees + Random Forest + Gradient Boosting
""")
    st.info(f"طول الذاكرة المستخدم: {bundle['k']} نافذة = {bundle['k'] * 0.02:.2f} ثانية")
    results = pd.DataFrame({"المقياس": ["Accuracy", "Precision", "Recall", "F1", "MCC"],
                            "تقسيم زمني (الواقعي)": [0.9739, 0.987, 0.9085, 0.9219, 0.9592],
                            "تقسيم عشوائي (متفائل)": [0.9989, 0.9998, 0.9955, 0.9976, 0.9982]})
    st.table(results.set_index("المقياس"))
    st.warning("البيانات من تجارب معملية (GPVS-Faults)، وهذا عرض تعليمي وليس نظام حماية معتمد.")
