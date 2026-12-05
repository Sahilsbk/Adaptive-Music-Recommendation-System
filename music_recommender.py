import json
import os
import random
import time
from pathlib import Path
from urllib.parse import quote_plus

import joblib
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from google_auth_oauthlib.flow import Flow
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from spotipy import Spotify
from spotipy.exceptions import SpotifyException
from spotipy.oauth2 import SpotifyClientCredentials
from streamlit_autorefresh import st_autorefresh

# -----------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------
load_dotenv()
SPOTIFY_CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID", "").strip()
SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET", "").strip()
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/").strip()
GOOGLE_CLIENT_SECRET_FILE = os.getenv("GOOGLE_CLIENT_SECRET_FILE", "client_secret_1.json")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8501")
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "models/mood_random_forest.joblib")
)
SCOPES = ["https://www.googleapis.com/auth/fitness.heart_rate.read"]
FEATURES = ["age", "heart_rate_before", "stress_dass_before", "stress_watch_before"]
MOODS = ["relaxing", "cheerful", "soothing"]
ALPHA = 0.15
EPSILON = 0.20

st.set_page_config(page_title="Adaptive Music Recommender", page_icon="🎵", layout="wide")
st.title("🎵 Adaptive Music Recommendation System")
st.caption("Personalized music recommendations using heart rate, stress assessment, machine learning, and feedback-based learning.")

# -----------------------------------------------------------
# SESSION STATE
# -----------------------------------------------------------
def init_state():
    defaults = {
        "credentials": None, "access_token": None, "latest_hr": None,
        "recommended_songs": [], "mood_text": "", "selected_song": None,
        "model": None, "metrics": "", "session_inputs": None,
        "spotify_error": "", "db_available": False,
        "prediction_method": "",
        "spotify_status": "",
        "feedback_status": "",
        "feedback_status_type": "",
        "q_update_message": "",
        "training_message": "",
        "feedback_saved": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()

# -----------------------------------------------------------
# DATABASE (graceful fallback if MongoDB is unavailable)
# -----------------------------------------------------------
@st.cache_resource
def get_database():
    mongo_client = MongoClient(
        MONGODB_URI,
        serverSelectionTimeoutMS=2000
    )

    database = mongo_client[
        os.getenv("MONGODB_DATABASE", "music_feedback_live")
    ]

    return (
        mongo_client,
        database["feedbacks"],
        database["song_values"]
    )


try:
    mongo_client, feedback_collection, q_collection = get_database()

    # Check database availability on each Streamlit rerun.
    mongo_client.admin.command("ping")

    st.session_state.db_available = True

except (PyMongoError, ValueError):
    mongo_client = None
    feedback_collection = None
    q_collection = None

    st.session_state.db_available = False


if not st.session_state.db_available:
    st.warning(
        "MongoDB is not available. Recommendations still work, "
        "but feedback and learned Q-values cannot be persisted "
        "until MongoDB is running."
    )

    if st.button("🔄 Retry MongoDB connection"):
        st.rerun()

# -----------------------------------------------------------
# SPOTIFY API
# -----------------------------------------------------------
def get_spotify_client():
    if not SPOTIFY_CLIENT_ID or not SPOTIFY_CLIENT_SECRET:
        return None
    try:
        auth = SpotifyClientCredentials(
            client_id=SPOTIFY_CLIENT_ID,
            client_secret=SPOTIFY_CLIENT_SECRET,
        )
        return Spotify(auth_manager=auth, requests_timeout=10, retries=2)
    except Exception as exc:
        st.session_state.spotify_error = str(exc)
        return None

spotify = get_spotify_client()

# -----------------------------------------------------------
# GOOGLE FIT AUTHENTICATION AND HEART-RATE RETRIEVAL
# Preserve the original Google Fit scope, endpoint, 24-hour window,
# 60-second aggregation buckets, and 15-second UI refresh.
# -----------------------------------------------------------
def build_google_flow():
    secret_path = Path(GOOGLE_CLIENT_SECRET_FILE)
    if not secret_path.exists():
        return None
    return Flow.from_client_secrets_file(
        str(secret_path), scopes=SCOPES, redirect_uri=GOOGLE_REDIRECT_URI
    )

try:
    if "code" in st.query_params and st.session_state.credentials is None:
        flow = build_google_flow()
        if flow is None:
            st.error(f"Google OAuth file not found: {GOOGLE_CLIENT_SECRET_FILE}")
        else:
            flow.fetch_token(code=st.query_params["code"])
            creds = flow.credentials
            st.session_state.credentials = json.loads(creds.to_json())
            st.session_state.access_token = creds.token
            st.query_params.clear()
            st.success("Authenticated with Google Fit.")
except Exception as exc:
    st.error(f"Google Fit authentication failed: {exc}")

if st.session_state.credentials is None:
    flow = build_google_flow()
    if flow is not None:
        auth_url, _ = flow.authorization_url(prompt="consent")
        st.markdown(f"[🔐 Authenticate with Google Fit]({auth_url})")
    else:
        st.caption("Google Fit is optional for local testing. Add your OAuth client JSON file to enable watch heart-rate retrieval.")


def get_heart_rate(access_token):
    url = "https://www.googleapis.com/fitness/v1/users/me/dataset:aggregate"
    headers = {"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"}
    end_time = int(time.time() * 1000)
    start_time = end_time - (24 * 60 * 60 * 1000)
    body = {
        "aggregateBy": [{"dataTypeName": "com.google.heart_rate.bpm"}],
        "bucketByTime": {"durationMillis": 60000},
        "startTimeMillis": start_time,
        "endTimeMillis": end_time,
    }
    try:
        response = requests.post(url, headers=headers, json=body, timeout=15)
        response.raise_for_status()
        data = response.json()
        readings = []
        for bucket in data.get("bucket", []):
            for dataset in bucket.get("dataset", []):
                for point in dataset.get("point", []):
                    for value in point.get("value", []):
                        reading = value.get("fpVal")
                        if reading is not None:
                            readings.append(float(reading))
        return readings[-1] if readings else None
    except requests.RequestException as exc:
        st.warning(f"Could not retrieve Google Fit heart-rate data: {exc}")
        return None

# -----------------------------------------------------------
# DASS-21 STRESS SUBSCALE (7 ITEMS)
# -----------------------------------------------------------
def dass21_stress_questions(label):
    st.subheader(f"DASS-21 Stress Subscale — {label}")
    questions = [
        "I found it hard to wind down",
        "I tended to over-react to situations",
        "I felt that I was using a lot of nervous energy",
        "I found myself getting agitated",
        "I found it difficult to relax",
        "I was intolerant of anything that kept me from getting on with what I was doing",
        "I felt that I was rather touchy",
    ]
    total = 0
    for index, question in enumerate(questions, start=1):
        total += st.radio(question, [0, 1, 2, 3], key=f"{label}_q{index}", horizontal=True)
    score = total * 2
    st.markdown(f"**Stress subscale score: {score}/42**")
    return score


def choose_stress_score(dass_score, watch_score):
    # Put both measures on a 0–100 scale before comparing them.
    dass_normalized = (dass_score / 42.0) * 100.0
    watch_normalized = float(watch_score)
    if abs(dass_normalized - watch_normalized) <= 10:
        return watch_normalized, "Watch stress input"
    return dass_normalized, "DASS-21 normalized to 0–100"


def infer_rule_based_mood(heart_rate, stress_0_100):
    if stress_0_100 >= 70 or heart_rate >= 110:
        return "relaxing"
    if heart_rate <= 60 and stress_0_100 <= 30:
        return "cheerful"
    return "soothing"

# -----------------------------------------------------------
# MODEL: RANDOM FOREST + PERSISTENCE + HOLDOUT EVALUATION
# The model learns from self-reported mood labels collected
# during listening sessions. The rule-based policy provides
# initial recommendations when a trained model is unavailable.
# These mood categories are not clinically validated labels.
# -----------------------------------------------------------
def make_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=2,
            class_weight="balanced", random_state=42,
        )),
    ])


def load_saved_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            return None
    return None

if st.session_state.model is None:
    st.session_state.model = load_saved_model()


def train_model_from_feedback():
    if feedback_collection is None:
        return "MongoDB is unavailable; model training was skipped."

    try:
        rows = list(
            feedback_collection.find(
                {},
                {"_id": 0, **{f: 1 for f in FEATURES}, "mood": 1}
            )
        )

        df = pd.DataFrame(rows)

        if len(df) < 12:
            return (
                f"Collected {len(df)} feedback records. "
                "At least 12 are needed before training."
            )

        if not set(FEATURES + ["mood"]).issubset(df.columns):
            return "Feedback records are missing required training fields."

        # Retain only records with supported mood labels.
        df = df.dropna(subset=["mood"]).copy()
        df["mood"] = df["mood"].astype(str).str.strip().str.lower()
        df = df[df["mood"].isin(MOODS)].copy()

        # Convert model features to numeric values.
        df[FEATURES] = df[FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )

        # Validate numerical features against application input ranges.
        feature_ranges = {
            "age": (5, 120),
            "heart_rate_before": (1, 220),
            "stress_dass_before": (0, 42),
            "stress_watch_before": (0, 100),
        }

        for feature, (minimum, maximum) in feature_ranges.items():
            df[feature] = df[feature].where(
                df[feature].between(minimum, maximum)
            )

        # Exclude records with no usable feature values.
        df = df.dropna(subset=FEATURES, how="all")

        # Verify the minimum number of valid training records.
        if len(df) < 12:
            return (
                f"Collected {len(df)} valid feedback records. "
                "At least 12 are needed before training."
            )

        X = df[FEATURES]
        y = df["mood"]

        # Ensure sufficient class representation.
        counts = y.value_counts()

        if len(counts) < 2 or counts.min() < 2:
            return (
                "More examples across at least two mood categories "
                "are needed for a stratified evaluation."
            )

        # Create stratified training and evaluation datasets.
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y
        )

        # Train the Random Forest pipeline.
        model = make_model()
        model.fit(X_train, y_train)

        # Evaluate the model on held-out data.
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        report = classification_report(
            y_test,
            predictions,
            zero_division=0
        )

        # Persist the trained model.
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)

        # Update the active application model and evaluation metrics.
        st.session_state.model = model

        st.session_state.metrics = (
            f"**Holdout accuracy:** {accuracy * 100:.1f}%\n\n"
            f"**Evaluation set:** {len(y_test)} records\n\n"
            f"```text\n{report}\n```"
        )

        return (
            "Random Forest trained on user-reported mood labels, "
            "evaluated on a held-out split, and saved with Joblib."
        )

    except (PyMongoError, ValueError, OSError) as exc:
        return f"Model training could not be completed: {exc}"

# -----------------------------------------------------------
# CONTEXTUAL BANDIT / Q-VALUE HELPERS
# Epsilon-greedy selection uses each track's learned expected reward.
# -----------------------------------------------------------
def load_q_values(state_key):
    if q_collection is None:
        return {}

    try:
        return {
            doc["track_id"]: float(doc.get("q_value", 0.5))
            for doc in q_collection.find(
                {
                    "state_key": state_key,
                    "track_id": {"$type": "string"}
                },
                {
                    "_id": 0,
                    "track_id": 1,
                    "q_value": 1
                }
            )
        }
    except PyMongoError:
        return {}

def select_songs_epsilon_greedy(songs, state_key, count=5):
    if not songs:
        return []

    q_values = load_q_values(state_key)

    # Remove duplicate tracks using their unique Spotify IDs.
    unique_songs = {}

    for song in songs:
        track_id = song.get("track_id")

        if track_id and track_id not in unique_songs:
            unique_songs[track_id] = song

    ranked = sorted(
        unique_songs.values(),
        key=lambda song: q_values.get(song["track_id"], 0.5),
        reverse=True
    )

    selected = []
    pool = ranked.copy()
    target_count = min(count, len(pool))

    while pool and len(selected) < target_count:
        if random.random() < EPSILON:
            choice = random.choice(pool)
        else:
            best_value = max(
                q_values.get(song["track_id"], 0.5)
                for song in pool
            )

            best = [
                song for song in pool
                if q_values.get(song["track_id"], 0.5) == best_value
            ]

            choice = random.choice(best)

        selected.append(choice)
        pool.remove(choice)

    return selected


def update_song_value(state_key, track_id, song_name, reward):
    if q_collection is None:
        raise RuntimeError("Q-value collection is unavailable.")

    if not isinstance(track_id, str) or not track_id.strip():
        raise ValueError("A valid Spotify track ID is required.")

    existing = q_collection.find_one({
        "state_key": state_key,
        "track_id": track_id
    })

    old_value = (
        float(existing.get("q_value", 0.5))
        if existing else 0.5
    )

    new_value = old_value + ALPHA * (float(reward) - old_value)

    q_collection.update_one(
        {
            "state_key": state_key,
            "track_id": track_id
        },
        {
            "$set": {
                "song_name": song_name,
                "q_value": new_value
            },
            "$inc": {"selections": 1}
        },
        upsert=True,
    )

    return new_value

# -----------------------------------------------------------
# INPUTS
# -----------------------------------------------------------
manual_hr = 0.0
col_hr, col_manual = st.columns(2)
with col_hr:
    st.subheader("💓 Heart-rate input")
    if st.session_state.access_token:
        watch_hr = get_heart_rate(st.session_state.access_token)
        if watch_hr is not None:
            st.session_state.latest_hr = watch_hr
            st.metric("Google Fit heart rate", f"{watch_hr:.0f} BPM")
        else:
            st.info("No recent Google Fit heart-rate reading was returned.")
    else:
        st.info("Connect Google Fit to retrieve watch readings, or enter heart rate manually.")
with col_manual:
    manual_hr = st.number_input("Manual heart rate (BPM; use 0 to use Google Fit)", 0.0, 220.0, 0.0, 1.0)

stress_watch_before = st.slider("Stress estimate from watch (0–100)", 0, 100, 30)
genre_preference = st.selectbox("Preferred genre", ["Classical", "Rock", "Romantic"])
age = st.number_input("Age", 5, 120, 25)

mood_label = st.selectbox(
    "How would you describe your mood before listening?",
    MOODS,
    key="mood_label_before"
)

st.divider()
stress_dass_before = dass21_stress_questions("Before listening")
stress_used, stress_source = choose_stress_score(stress_dass_before, stress_watch_before)
st.info(f"Prediction stress input: {stress_used:.1f}/100 ({stress_source})")

hr_input = manual_hr if manual_hr > 0 else st.session_state.latest_hr

# -----------------------------------------------------------
# RECOMMENDATIONS
# -----------------------------------------------------------
if st.button("🎧 Get recommendations", type="primary"):
    if hr_input is None:
        st.error("No heart-rate reading is available. Enter a manual value or connect Google Fit.")
    else:
        model = st.session_state.model

        if model is not None:
            try:
                features = pd.DataFrame(
                    [[age, hr_input, stress_dass_before, stress_watch_before]],
                    columns=FEATURES
                )

                mood = str(model.predict(features)[0])

                if mood not in MOODS:
                    raise ValueError("Model returned an unsupported mood category.")

                st.session_state.prediction_method = "random_forest"

            except Exception:
                mood = infer_rule_based_mood(hr_input, stress_used)
                st.session_state.prediction_method = "rule_based"

                st.warning(
                    "Random Forest prediction could not be completed. "
                    "Using the rule-based recommendation policy instead."
                )
        else:
            mood = infer_rule_based_mood(hr_input, stress_used)
            st.session_state.prediction_method = "rule_based"
        st.session_state.mood_text = mood
        st.session_state.feedback_status = ""
        st.session_state.feedback_status_type = ""
        st.session_state.q_update_message = ""
        st.session_state.training_message = ""
        st.session_state.feedback_saved = False
        st.session_state.session_inputs = {
            "self_reported_mood": mood_label,
            "age": int(age), "heart_rate_before": float(hr_input),
            "stress_dass_before": int(stress_dass_before),
            "stress_watch_before": int(stress_watch_before),
            "stress_used_before": float(stress_used),
            "stress_source_before": stress_source,
            "genre_preference": genre_preference,
        }
        query = f"{mood} {genre_preference} raga"
        songs = []
        st.session_state.spotify_status = ""
        if spotify is not None:
            try:
                results = spotify.search(q=query, type="track", limit=10)
                for track in results.get("tracks", {}).get("items", []):
                    track_id = track.get("id")

                    if not track_id:
                        continue

                    urls = track.get("external_urls", {})

                    songs.append({
                        "track_id": track_id,
                        "name": track.get("name", "Unknown track"),
                        "artist": ", ".join(a.get("name", "") for a in track.get("artists", [])),
                        "url": urls.get("spotify", ""),
                        "is_fallback": False,
                    })
            except SpotifyException as exc:
                st.session_state.spotify_status = (
                    f"Spotify API request failed: {exc}"
                )
            except Exception as exc:
                st.session_state.spotify_status = (
                    f"Could not retrieve Spotify tracks: {exc}"
                )
        else:
            st.session_state.spotify_status = (
                "Spotify credentials are not configured or "
                "the Spotify client could not be initialized. "
                "Using Spotify search links as a fallback."
            )
        if songs:
            state_key = f"{mood}|{genre_preference}"
            st.session_state.recommended_songs = select_songs_epsilon_greedy(songs, state_key)
        else:
            if not st.session_state.spotify_status:
                st.session_state.spotify_status = (
                "Spotify returned no matching tracks. "
                "Using a Spotify search link as a fallback."
            )

            # Keep a functional discovery path without pretending the API returned tracks.
            search_url = "https://open.spotify.com/search/" + quote_plus(query)
            st.session_state.recommended_songs = [{
                "track_id": None,
                "name": f"Search Spotify for: {query}",
                "artist": "Spotify search",
                "url": search_url,
                "is_fallback": True,
            }]

# -----------------------------------------------------------
# DISPLAY RECOMMENDATIONS AND COLLECT FEEDBACK
# -----------------------------------------------------------
if st.session_state.mood_text:
    if st.session_state.prediction_method == "random_forest":
        st.success(
            f"Random Forest predicted mood: **{st.session_state.mood_text.upper()}**"
        )
    else:
        st.info(
            f"Using the initial rule-based mood policy: "
            f"**{st.session_state.mood_text.upper()}**. "
            "The Random Forest activates after enough feedback is collected."
        )
if st.session_state.spotify_status:
    st.warning(st.session_state.spotify_status)
if st.session_state.recommended_songs:
    st.subheader("🎶 Recommended songs")
    for song in st.session_state.recommended_songs:
        st.markdown(f"• **{song['name']}** — {song['artist']}  [▶ Listen]({song['url']})")
    song_options = {
        song.get("track_id") or "spotify_search_fallback": song
        for song in st.session_state.recommended_songs
    }

    st.session_state.selected_song = st.selectbox(
        "Which recommendation did you listen to?",
        options=list(song_options.keys()),
        format_func=lambda song_id: (
            f"{song_options[song_id]['name']} — "
            f"{song_options[song_id]['artist']}"
        )
    )

if st.session_state.selected_song and st.session_state.session_inputs:
    st.divider()
    st.subheader("🩺 After-listening feedback")
    hr_after = st.number_input(
        "Heart rate after listening (BPM)",
        min_value=1.0,
        max_value=220.0,
        value=80.0,
        step=1.0
    )
    stress_watch_after = st.slider("Stress estimate from watch after listening (0–100)", 0, 100, 30)
    stress_dass_after = dass21_stress_questions("After listening")
    stress_used_after, stress_source_after = choose_stress_score(stress_dass_after, stress_watch_after)
    st.info(f"After-listening stress input: {stress_used_after:.1f}/100 ({stress_source_after})")
    before = st.session_state.session_inputs
    hr_improved = hr_after > 0 and hr_after < before["heart_rate_before"]
    stress_improved = stress_used_after < before["stress_used_before"]
    reward = 1 if (hr_improved and stress_improved) else 0
    st.write(f"Feedback outcome: {'Positive' if reward else 'No positive improvement recorded'}")

    if st.button(
        "💾 Save listening session",
        disabled=st.session_state.feedback_saved
    ):
        selected = next(
            (
                s for s in st.session_state.recommended_songs
                if (s.get("track_id") or "spotify_search_fallback")
                == st.session_state.selected_song
            ),
            None
        )
        if selected is None:
            st.error("Please select a recommended song.")
        else:
            state_key = f"{st.session_state.mood_text}|{before['genre_preference']}"
            document = {
                **before,
                "heart_rate_after": float(hr_after),
                "stress_watch_after": int(stress_watch_after),
                "stress_dass_after": int(stress_dass_after),
                "stress_used_after": float(stress_used_after),
                "stress_source_after": stress_source_after,
                "reward": int(reward),
                "mood": before["self_reported_mood"],
                "predicted_mood": st.session_state.mood_text,
                "q_state": state_key,
                "track_id": selected.get("track_id"),
                "song_name": selected["name"],
                "artist": selected["artist"],
                "is_fallback": selected.get("is_fallback", False),
                "q_value": None,
                "created_at": time.time(),
            }
            if feedback_collection is not None:
                try:
                    result = feedback_collection.insert_one(document)

                    st.session_state.feedback_saved = True
                    st.session_state.feedback_status = (
                        f"Feedback for '{selected['name']}' saved to MongoDB."
                    )
                    st.session_state.feedback_status_type = "success"

                except PyMongoError as exc:
                    st.session_state.feedback_status = (
                        f"Could not save feedback to MongoDB: {exc}"
                    )
                    st.session_state.feedback_status_type = "error"


                if st.session_state.feedback_saved:
                    if selected.get("is_fallback") or not selected.get("track_id"):
                        st.session_state.q_update_message = (
                            "Listening feedback was saved. "
                            "Track-level Q-value learning was skipped "
                            "because this recommendation was a Spotify search link."
                        )

                    else:
                        try:
                            q_value = update_song_value(
                                state_key,
                                selected["track_id"],
                                selected["name"],
                                reward
                            )

                            feedback_collection.update_one(
                                {"_id": result.inserted_id},
                                {"$set": {"q_value": float(q_value)}}
                            )

                            st.session_state.q_update_message = (
                                f"Updated Q(state, track) value for "
                                f"{state_key}: {q_value:.3f}"
                            )

                        except (PyMongoError, RuntimeError, ValueError) as exc:
                            st.session_state.q_update_message = (
                                f"Feedback was saved, but the Q-value "
                                f"update could not be fully completed: {exc}"
                            )

                    st.session_state.training_message = (
                        train_model_from_feedback()
                    )

                    st.rerun()

            else:
                st.session_state.feedback_status = (
                    "Session feedback was not persisted because "
                    "MongoDB is unavailable."
                )
                st.session_state.feedback_status_type = "warning"

if st.session_state.feedback_status:
    if st.session_state.feedback_status_type == "success":
        st.success(st.session_state.feedback_status)
    elif st.session_state.feedback_status_type == "error":
        st.error(st.session_state.feedback_status)
    else:
        st.warning(st.session_state.feedback_status)

if st.session_state.q_update_message:
    st.info(st.session_state.q_update_message)

if st.session_state.training_message:
    st.write(st.session_state.training_message)

if st.session_state.metrics:
    st.subheader("📊 Random Forest evaluation")
    st.markdown(st.session_state.metrics)

# Automatically refresh only when Google Fit is being used.
if st.session_state.access_token and manual_hr == 0:
    st_autorefresh(interval=15000, key="refresh_hr")
