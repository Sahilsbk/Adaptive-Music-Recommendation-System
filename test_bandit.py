
import ast
import random
from pathlib import Path
from collections import Counter
from unittest.mock import patch

# Extract the actual selection function from the application.
source_path = Path(__file__).with_name("music_recommender.py")
tree = ast.parse(source_path.read_text(encoding="utf-8"))

function_node = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "select_songs_epsilon_greedy"
)

q_values = {
    "track_a": 0.9,
    "track_b": 0.7,
    "track_c": 0.5,
    "track_d": 0.3,
    "track_e": 0.1
}

namespace = {
    "random": random,
    "EPSILON": 0.20,
    "load_q_values": lambda state_key: q_values.copy()
}

module = ast.Module(
    body=[function_node],
    type_ignores=[]
)

exec(
    compile(module, str(source_path), "exec"),
    namespace
)

select_songs = namespace["select_songs_epsilon_greedy"]

state_key = "soothing|Classical"

songs = [
    {
        "track_id": f"track_{letter.lower()}",
        "name": f"Song {letter}",
        "artist": f"Artist {letter}",
        "url": "",
        "is_fallback": False
    }
    for letter in "ABCDE"
]

print("\n===== TRACK-ID BANDIT TESTING =====")

# Test 1: Exploitation.
with patch("random.random", return_value=0.99):
    selected = select_songs(songs, state_key, count=3)

assert [s["track_id"] for s in selected] == [
    "track_a", "track_b", "track_c"
]

print("\nPASS: Exploitation")
print("Selected:", [s["name"] for s in selected])

# Test 2: Exploration.
random.seed(42)

with patch("random.random", return_value=0.0):
    explored = Counter(
        select_songs(songs, state_key, count=1)[0]["track_id"]
        for _ in range(1000)
    )

assert len(explored) == 5

print("\nPASS: Exploration")
print(dict(explored))

# Test 3: Duplicate track IDs.
duplicate_songs = songs + [
    songs[0].copy(),
    songs[1].copy()
]

for _ in range(100):
    selected = select_songs(
        duplicate_songs, state_key, count=10
    )

    selected_ids = [s["track_id"] for s in selected]

    assert len(selected_ids) == 5
    assert len(selected_ids) == len(set(selected_ids))

print("\nPASS: Duplicate track ID prevention")

# Test 4: Recommendation count and empty input.
assert len(select_songs(songs, state_key, count=3)) == 3
assert len(select_songs(songs, state_key, count=10)) == 5
assert select_songs([], state_key) == []
assert select_songs(songs, state_key, count=0) == []

print("\nPASS: Recommendation count and empty input")

# Test 5: Learned Q-values influence recommendations.
def measure_frequency(trials=10000):
    random.seed(42)

    return Counter(
        select_songs(songs, state_key, count=1)[0]["track_id"]
        for _ in range(trials)
    )


before = measure_frequency()

q_values["track_e"] = 0.95

after = measure_frequency()

assert before.most_common(1)[0][0] == "track_a"
assert after.most_common(1)[0][0] == "track_e"

print("\nSelection frequency BEFORE learning:")

for track_id, count in before.most_common():
    print(f"{track_id}: {count / 100:.2f}%")

print("\nSelection frequency AFTER learning:")

for track_id, count in after.most_common():
    print(f"{track_id}: {count / 100:.2f}%")

print("\nPASS: Learned Q-values influence recommendations")

# Test 6: Identical song names with different track IDs.
same_name_songs = [
    {
        "track_id": "stay_001",
        "name": "Stay",
        "artist": "Artist A",
        "url": "",
        "is_fallback": False
    },
    {
        "track_id": "stay_002",
        "name": "Stay",
        "artist": "Artist B",
        "url": "",
        "is_fallback": False
    }
]

q_values["stay_001"] = 0.85
q_values["stay_002"] = 0.35

with patch("random.random", return_value=0.99):
    selected = select_songs(
        same_name_songs, state_key, count=2
    )

assert len(selected) == 2
assert selected[0]["track_id"] == "stay_001"
assert selected[1]["track_id"] == "stay_002"

print("\nPASS: Identical song names remain independent")

for song in selected:
    print(
        f"{song['name']} - {song['artist']} | "
        f"ID: {song['track_id']} | "
        f"Q-value: {q_values[song['track_id']]}"
    )

# Test 7: Fallback exclusion from track selection.
fallback = {
    "track_id": None,
    "name": "Search Spotify for: soothing Classical raga",
    "artist": "Spotify search",
    "url": "",
    "is_fallback": True
}

selected = select_songs(
    songs + [fallback], state_key, count=10
)

assert len(selected) == 5
assert all(s.get("track_id") for s in selected)
assert all(not s.get("is_fallback") for s in selected)

assert select_songs([fallback], state_key) == []

print("\nPASS: Fallback search links excluded from track selection")

# Test 8: Unseen tracks receive default Q-value of 0.5.
unknown_track = {
    "track_id": "unseen_track",
    "name": "New Song",
    "artist": "New Artist",
    "url": "",
    "is_fallback": False
}

with patch("random.random", return_value=0.99):
    selected = select_songs(
        [songs[3], unknown_track, songs[0]],
        state_key,
        count=3
    )

assert [s["track_id"] for s in selected] == [
    "track_a",
    "unseen_track",
    "track_d"
]

print("\nPASS: Unseen tracks receive default Q-value")

print("\n===== ALL 8 TRACK-ID BANDIT TESTS PASSED =====")
