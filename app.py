import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Next Play: Steam Games", page_icon="🎮", layout="wide")

MODEL = "gemini-flash-lite-latest"


# ---------------------------------------------------------------- data
@st.cache_data
def load_games(path_or_file):
    return pd.read_csv(path_or_file)


class Game_Finder:
    def __init__(self, games):
        self.games = games

    # Games with the highest number of concurrent players.
    def online_players(self, n):
        best = self.games.sort_values("peak_ccu", ascending=False)
        return best[["name", "peak_ccu"]].head(n)

    # Games with the longest average playtime.
    def average_play_time(self, n):
        longest = self.games.sort_values("avg_playtime_hours", ascending=False)
        return longest[["name", "avg_playtime_hours"]].head(n)

    # Games with the highest percent of positive reviews (with a minimum review count).
    def top_positive_games(self, n, min_reviews=90):
        filtered = self.games[self.games["num_reviews_total"] >= min_reviews]
        best = filtered.sort_values("pct_pos_total", ascending=False)
        return best[["name", "pct_pos_total"]].head(n)

    # Instant, no-AI blend of all three factors using the streamer's weights.
    def blended_rank(self, n, w_crowd, w_stay, w_happy, min_reviews=90):
        df = self.games[self.games["num_reviews_total"] >= min_reviews].copy()
        total = w_crowd + w_stay + w_happy
        if df.empty or total == 0:
            return df.head(0)
        df["score"] = (
            w_crowd * df["peak_ccu"].rank(pct=True)
            + w_stay * df["avg_playtime_hours"].rank(pct=True)
            + w_happy * df["pct_pos_total"].rank(pct=True)
        ) / total * 100
        cols = ["name", "score", "peak_ccu", "avg_playtime_hours", "pct_pos_total"]
        return df.sort_values("score", ascending=False)[cols].head(n)


# ---------------------------------------------------------------- Gemini
@st.cache_resource
def get_client():
    from google import genai

    key = st.secrets.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        return None
    return genai.Client(api_key=key)


class GameAdvisor:
    def __init__(self):
        self.client = get_client()

    # Streams Gemini's answer so words appear right away instead of one long wait.
    def stream(self, text):
        from google.genai import types

        config = types.GenerateContentConfig(
            max_output_tokens=150,  # short answer = fast answer
            temperature=0.7,
            thinking_config=types.ThinkingConfig(thinking_budget=0),  # skip "thinking" delay
        )
        for chunk in self.client.models.generate_content_stream(
            model=MODEL, contents=text, config=config
        ):
            if chunk.text:
                yield chunk.text


# ---------------------------------------------------------------- UI
st.title("🎮 Next Play: Steam Games")
st.caption(
    "Helps streamers decide what to play next by looking at crowds, staying power, and reviews."
)

# Load the CSV from the repo, or let the user upload one.
if os.path.exists("steam_games.csv"):
    games = load_games("steam_games.csv")
else:
    uploaded = st.file_uploader("Upload steam_games.csv", type="csv")
    if uploaded is None:
        st.info("Add steam_games.csv next to app.py (or upload it above) to get started.")
        st.stop()
    games = load_games(uploaded)

finder = Game_Finder(games)

with st.sidebar:
    st.header("⚙️ Controls")
    n = st.slider("How many games to show", 3, 20, 5)
    min_reviews = st.slider("Minimum reviews (for satisfaction)", 0, 5000, 90, step=10)
    st.subheader("What matters to you?")
    w_crowd = st.slider("🎮 Crowds", 0, 10, 5)
    w_stay = st.slider("⏳ Staying power", 0, 10, 5)
    w_happy = st.slider("⭐ Satisfaction", 0, 10, 5)
    st.caption(f"{len(games):,} games loaded")

crowds = finder.online_players(n)
stay = finder.average_play_time(n)
happy = finder.top_positive_games(n, min_reviews)

tab1, tab2, tab3 = st.tabs(["🎮 Crowds", "⏳ Staying Power", "⭐ Satisfaction"])
medals = ["🥇", "🥈", "🥉"]

with tab1:
    st.subheader("Most players online at once")
    for medal, (_, r) in zip(medals, crowds.head(3).iterrows()):
        st.write(f"{medal} **{r['name']}** - {int(r['peak_ccu']):,} players")
    st.bar_chart(crowds.set_index("name")["peak_ccu"])

with tab2:
    st.subheader("Longest average play time")
    for medal, (_, r) in zip(medals, stay.head(3).iterrows()):
        st.write(f"{medal} **{r['name']}** - {r['avg_playtime_hours']} hours")
    st.bar_chart(stay.set_index("name")["avg_playtime_hours"])

with tab3:
    st.subheader("Highest positive reviews")
    for medal, (_, r) in zip(medals, happy.head(3).iterrows()):
        st.write(f"{medal} **{r['name']}** - {r['pct_pos_total']}% positive")
    st.bar_chart(happy.set_index("name")["pct_pos_total"])

st.divider()

# ---- Instant pick (no AI, no waiting)
st.header("🎯 Your Next Play")
blend = finder.blended_rank(n, w_crowd, w_stay, w_happy, min_reviews)
if blend.empty:
    st.warning("Nothing matches those settings. Lower the minimum reviews or raise a weight.")
    st.stop()

top = blend.iloc[0]
st.success(f"**{top['name']}** is the best match for your weights (score {top['score']:.0f}/100).")
with st.expander("See the full blended ranking"):
    st.dataframe(blend, use_container_width=True, hide_index=True)

# ---- Gemini explanation (only runs on click, streams, cached)
st.subheader("🤖 Ask Gemini")
advisor = GameAdvisor()

if advisor.client is None:
    st.info("Add GOOGLE_API_KEY to your Streamlit secrets to enable Gemini's pick.")
else:
    prompt = (
        "I am a streamer picking a Steam game to play next.\n"
        "Most players online:\n" + crowds.head(5).to_string(index=False) + "\n"
        "Longest play time:\n" + stay.head(5).to_string(index=False) + "\n"
        "Highest reviews:\n" + happy.head(5).to_string(index=False) + "\n"
        "Pick ONE game considering all factors and explain why in 2 sentences."
    )

    if "answers" not in st.session_state:
        st.session_state.answers = {}

    if st.button("Get Gemini's pick"):
        if prompt in st.session_state.answers:
            st.write(st.session_state.answers[prompt])  # instant, already asked
        else:
            try:
                answer = st.write_stream(advisor.stream(prompt))
                st.session_state.answers[prompt] = answer
            except Exception as e:
                st.error(f"Gemini couldn't answer right now: {e}")
