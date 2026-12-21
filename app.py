import streamlit as st
from fqa.engine import Engine

st.set_page_config(page_title="Field Quality Assistant", layout="wide")


@st.cache_resource
def get_engine():
    return Engine()


eng = get_engine()
st.title("Field Quality & Early-Warning Assistant")
st.caption("Hybrid retrieval over vehicle complaint records, with citations and refusal when evidence is missing.")

with st.sidebar:
    st.header("Filters")
    make = st.selectbox("Make", [""] + sorted(eng.df["make"].unique()))
    model = st.selectbox("Model", [""] + sorted(eng.df.loc[eng.df["make"] == make, "model"].unique()) if make else [""])
    ymin, ymax = int(eng.df["year"].min()), int(eng.df["year"].max())
    years = st.slider("Model year", ymin, ymax, (ymin, ymax))
    k = st.slider("Results", 3, 10, 5)

tab1, tab2 = st.tabs(["Ask", "Emerging issues"])
with tab1:
    q = st.text_input("Question", "recurring battery drain complaints on electric models")
    if q:
        r = eng.ask(q, k=k, make=make or None, model=model or None, year_min=years[0], year_max=years[1])
        (st.warning if r["refused"] else st.success)(r["answer"])
        st.caption(f"backend: {r['backend']} | evidence support score: {r['support']}")
        if not r["refused"]:
            st.dataframe([{k_: v for k_, v in s.items()} for s in r["sources"]], use_container_width=True)
with tab2:
    em = eng.emerging()
    st.dataframe(em, use_container_width=True)
    if len(em):
        top = em.iloc[0]
        d = eng.df[(eng.df.make == top.make) & (eng.df.model == top.model) & (eng.df.component == top.component)].dropna(subset=["faildate"])
        st.subheader(f"Trend: {top.make} {top.model} / {top.component}")
        st.bar_chart(d.groupby(d["faildate"].dt.to_period("Q").astype(str)).size())
