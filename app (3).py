import html
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Next Play: Steam Games", page_icon="🎮", layout="wide")

# Tried in order; the first one your API key can use wins.
# (thinking level, then None = no thinking setting, in case the SDK/model rejects it)
MODELS = [
    ("gemini-3.5-flash-lite", "minimal"),
    ("gemini-3.5-flash-lite", None),
    ("gemini-3.8-flash", "low"),
    ("gemini-3.8-flash", None),
]

# ---------------------------------------------------------------- theme
st.markdown(
    """
<style>
.stApp {
    background: radial-gradient(circle at 20% 0%, #1b1040 0%, #0b0b1a 45%, #070712 100%);
}
.hero-title {
    font-size: 3.2rem; font-weight: 900; letter-spacing: 1px; margin: 0;
    background: linear-gradient(90deg, #22d3ee, #a855f7, #f472b6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { color: #9ca3d4; font-size: 1.05rem; margin-bottom: 1.2rem; }
.pick-card {
    border: 2px solid #a855f7; border-radius: 20px; padding: 28px 32px; margin: 18px 0 8px 0;
    background: linear-gradient(135deg, rgba(168,85,247,.18), rgba(34,211,238,.10));
    box-shadow: 0 0 28px rgba(168,85,247,.45), inset 0 0 18px rgba(34,211,238,.10);
}
.pick-label { color: #22d3ee; font-weight: 700; letter-spacing: 3px; font-size: .85rem; }
.pick-name  { font-size: 2.6rem; font-weight: 900; color: #fff; margin: 6px 0 14px 0; line-height: 1.1; }
.chips { display: flex; gap: 12px; flex-wrap: wrap; }
.chip {
    padding: 8px 16px; border-radius: 999px; font-weight: 700; font-size: .95rem;
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.18); color: #e8e8ff;
}
.chip.c1 { border-color: #22d3ee; box-shadow: 0 0 10px rgba(34,211,238,.35); }
.chip.c2 { border-color: #a855f7; box-shadow: 0 0 10px rgba(168,85,247,.35); }
.chip.c3 { border-color: #f472b6; box-shadow: 0 0 10px rgba(244,114,182,.35); }
.mini-card {
    border: 1px solid rgba(255,255,255,.15); border-radius: 14px; padding: 14px 16px;
    background: rgba(255,255,255,.04); height: 100%;
}
.mini-rank { color: #f472b6; font-weight: 800; }
.mini-name { font-weight: 800; color: #fff; font-size: 1.05rem; }
.mini-stats { color: #9ca3d4; font-size: .85rem; margin-top: 4px; }
.why-box {
    border-left: 4px solid #22d3ee; padding: 10px 18px; margin-top: 10px;
    background: rgba(34,211,238,.07); border-radius: 0 12px 12px 0;
}
div.stButton > button {
    width: 100%; padding: 18px 0; font-size: 1.4rem; font-weight: 900; letter-spacing: 2px;
    border: 0; border-radius: 16px; color: white;
    background: linear-gradient(90deg, #06b6d4, #a855f7, #ec4899);
    box-shadow: 0 0 22px rgba(168,85,247,.6);
}
div.stButton > button:hover { filter: brightness(1.15); transform: scale(1.01); color: white; }
</style>
""",
    unsafe_allow_html=True,
)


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

    # Blends all three factors using the streamer's weights. Instant, no AI.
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
    from google.genai import types

    key = st.secrets.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        return None
    # v1beta is where the "-latest" model names live
    return genai.Client(api_key=key, http_options=types.HttpOptions(api_version="v1beta"))


class GameAdvisor:
    def __init__(self):
        self.client = get_client()

    # Streams the answer so words show up right away instead of one long wait.
    # If a model/setting isn't available for this key, quietly try the next one.
    def stream(self, text):
        from google.genai import types

        last_error = None
        for model, level in MODELS:
            started = False
            try:
                kwargs = {"max_output_tokens": 300}
                if level:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)
                config = types.GenerateContentConfig(**kwargs)
                for chunk in self.client.models.generate_content_stream(
                    model=model, contents=text, config=config
                ):
                    if chunk.text:
                        started = True
                        yield chunk.text
                return
            except Exception as e:
                last_error = e
                if started:
                    return
        raise last_error


# ---------------------------------------------------------------- header
st.markdown('<p class="hero-title">🎮 NEXT PLAY</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Stuck on what to stream? We weigh crowds, staying power, and reviews '
    "to pick your next game.</p>",
    unsafe_allow_html=True,
)

if os.path.exists("steam_games.csv"):
    games = load_games("steam_games.csv")
else:
    uploaded = st.file_uploader("Upload steam_games.csv", type="csv")
    if uploaded is None:
        st.info("Add steam_games.csv next to app.py (or upload it above) to get started.")
        st.stop()
    games = load_games(uploaded)

finder = Game_Finder(games)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🕹️ Tune your pick")
    w_crowd = st.slider("🔥 Big crowds", 0, 10, 5)
    w_stay = st.slider("⏳ Staying power", 0, 10, 5)
    w_happy = st.slider("⭐ Great reviews", 0, 10, 5)
    min_reviews = st.slider("Minimum reviews", 0, 5000, 90, step=10)
    st.caption(f"{len(games):,} games in the arena")

# ---------------------------------------------------------------- find my game
if st.button("🎯 FIND MY NEXT GAME"):
    blend = finder.blended_rank(4, w_crowd, w_stay, w_happy, min_reviews)
    st.session_state.blend = blend if not blend.empty else None
    st.session_state.searched = True

if st.session_state.get("searched"):
    blend = st.session_state.get("blend")
    if blend is None:
        st.warning("No games match those settings. Lower the minimum reviews or raise a weight.")
    else:
        top = blend.iloc[0]
        name = html.escape(str(top["name"]))
        st.markdown(
            f"""
<div class="pick-card">
  <div class="pick-label">YOUR NEXT GAME</div>
  <div class="pick-name">{name}</div>
  <div class="chips">
    <span class="chip c1">🔥 {int(top['peak_ccu']):,} players online</span>
    <span class="chip c2">⏳ {top['avg_playtime_hours']} avg hours</span>
    <span class="chip c3">⭐ {top['pct_pos_total']}% positive</span>
    <span class="chip">🏆 Match score {top['score']:.0f}/100</span>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        # Runner-ups
        st.markdown("##### Also in the running")
        cols = st.columns(3)
        for i, (col, (_, r)) in enumerate(zip(cols, blend.iloc[1:].iterrows()), start=2):
            col.markdown(
                f"""
<div class="mini-card">
  <span class="mini-rank">#{i}</span>
  <div class="mini-name">{html.escape(str(r['name']))}</div>
  <div class="mini-stats">🔥 {int(r['peak_ccu']):,} · ⏳ {r['avg_playtime_hours']}h · ⭐ {r['pct_pos_total']}%</div>
</div>
""",
                unsafe_allow_html=True,
            )

        # Gemini explains the pick (fast: short, streamed, cached)
        advisor = GameAdvisor()
        st.markdown("##### 🤖 Why this game?")
        if advisor.client is None:
            st.info("Add GOOGLE_API_KEY to your Streamlit secrets to see Gemini's explanation.")
        else:
            prompt = (
                "I am a streamer. My top pick for my next Steam game is "
                f"{top['name']} ({int(top['peak_ccu'])} peak players, "
                f"{top['avg_playtime_hours']} avg hours played, {top['pct_pos_total']}% positive reviews). "
                "Runners-up: "
                + "; ".join(str(x) for x in blend.iloc[1:]["name"])
                + ". Explain in 2 short sentences why this is a great game to stream."
            )
            answers = st.session_state.setdefault("answers", {})
            box = st.container()
            if prompt in answers:
                box.markdown(f'<div class="why-box">{answers[prompt]}</div>', unsafe_allow_html=True)
            else:
                try:
                    with box:
                        text = st.write_stream(advisor.stream(prompt))
                    answers[prompt] = text
                except Exception as e:
                    st.error(f"Gemini couldn't answer right now: {e}")

# ---------------------------------------------------------------- leaderboards
st.write("")
with st.expander("🏅 Browse the leaderboards"):
    n = st.slider("How many games per list", 3, 15, 5, key="n_lb")
    medals = ["🥇", "🥈", "🥉"] + [f"#{i}" for i in range(4, 16)]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**🔥 Crowds**")
        for m, (_, r) in zip(medals, finder.online_players(n).iterrows()):
            st.write(f"{m} {r['name']} - {int(r['peak_ccu']):,}")
    with c2:
        st.markdown("**⏳ Staying power**")
        for m, (_, r) in zip(medals, finder.average_play_time(n).iterrows()):
            st.write(f"{m} {r['name']} - {r['avg_playtime_hours']}h")
    with c3:
        st.markdown("**⭐ Satisfaction**")
        for m, (_, r) in zip(medals, finder.top_positive_games(n, min_reviews).iterrows()):
            st.write(f"{m} {r['name']} - {r['pct_pos_total']}%")
