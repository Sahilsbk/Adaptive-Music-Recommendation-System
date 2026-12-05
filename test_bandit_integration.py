
import ast
import random
from pathlib import Path
from collections import Counter
from uuid import uuid4
from unittest.mock import patch

from pymongo import MongoClient
from pymongo.errors import PyMongoError

client = MongoClient(
    "mongodb://127.0.0.1:27017/",
    serverSelectionTimeoutMS=2000
)

client.admin.command("ping")

# Create an isolated temporary database.
database_name = f"music_bandit_test_{uuid4().hex}"
database = client[database_name]
q_collection = database["song_values"]

# Extract actual application functions.
source_path = Path(__file__).with_name("music_recommender.py")
tree = ast.parse(source_path.read_text(encoding="utf-8"))

function_names = {
    "load_q_values",
    "select_songs_epsilon_greedy",
    "update_song_value"
}

function_nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in function_names
]

assert len(function_nodes) == 3

namespace = {
    "random": random,
    "EPSILON": 0.20,
    "ALPHA": 0.15,
    "q_collection": q_collection,
    "PyMongoError": PyMongoError
}

module = ast.Module(
    body=function_nodes,
    type_ignores=[]
)

exec(
    compile(module, str(source_path), "exec"),
    namespace
)

load_q_values = namespace["load_q_values"]
select_songs = namespace["select_songs_epsilon_greedy"]
update_song_value = namespace["update_song_value"]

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


def measure_frequency(trials=1000):
    random.seed(42)

    return Counter(
        select_songs(songs, state_key, count=1)[0]["track_id"]
        for _ in range(trials)
    )


def print_frequencies(counts):
    total = sum(counts.values())

    for track_id, count in counts.most_common():
        print(f"{track_id}: {100 * count / total:.2f}%")


try:
    print("\n===== TRACK-ID MONGODB INTEGRATION TEST =====")
    print(f"\nIsolated database: {database_name}")

    # Test 1: Initial track-specific persistence.
    initial_values = {
        "track_a": 0.9,
        "track_b": 0.7,
        "track_c": 0.5,
        "track_d": 0.3,
        "track_e": 0.1
    }

    q_collection.insert_many([
        {
            "state_key": state_key,
            "track_id": song["track_id"],
            "song_name": song["name"],
            "q_value": initial_values[song["track_id"]],
            "selections": 0
        }
        for song in songs
    ])

    assert q_collection.count_documents({}) == 5

    print("\nPASS: Initial track-specific Q-values stored")

    # Test 2: Retrieve persisted Q-values by track ID.
    assert load_q_values(state_key) == initial_values

    print("PASS: Q-values retrieved using track IDs")

    # Test 3: Recommendation behavior before learning.
    before = measure_frequency()

    print("\nSelection frequency BEFORE learning:")
    print_frequencies(before)

    assert before.most_common(1)[0][0] == "track_a"

    print("PASS: Recommendations use persisted track Q-values")

    # Test 4: Single positive reward.
    new_value = update_song_value(
        state_key, "track_e", "Song E", 1
    )

    assert abs(new_value - 0.235) < 1e-9

    stored = q_collection.find_one({
        "state_key": state_key,
        "track_id": "track_e"
    })

    assert abs(stored["q_value"] - 0.235) < 1e-9
    assert stored["selections"] == 1
    assert stored["song_name"] == "Song E"

    print("\nPASS: Positive reward persisted by track ID")
    print(f"Track E Q-value: 0.100 -> {new_value:.3f}")

    # Test 5: Repeated learning.
    for _ in range(19):
        new_value = update_song_value(
            state_key, "track_e", "Song E", 1
        )

    expected_final = 1 - 0.9 * 0.85 ** 20

    stored = q_collection.find_one({
        "state_key": state_key,
        "track_id": "track_e"
    })

    assert abs(stored["q_value"] - expected_final) < 1e-9
    assert stored["selections"] == 20

    print("\nPASS: Repeated learning updates persisted")
    print(f"Track E final Q-value: {new_value:.6f}")

    # Test 6: Recommendations adapt after learning.
    after = measure_frequency()

    print("\nSelection frequency AFTER learning:")
    print_frequencies(after)

    assert after.most_common(1)[0][0] == "track_e"
    assert after["track_e"] > before["track_e"]

    print("PASS: Persisted learning changes recommendations")

    # Test 7: Non-positive reward.
    previous_value = new_value

    decreased_value = update_song_value(
        state_key, "track_e", "Song E", 0
    )

    assert abs(
        decreased_value - previous_value * 0.85
    ) < 1e-9

    stored = q_collection.find_one({
        "state_key": state_key,
        "track_id": "track_e"
    })

    assert abs(stored["q_value"] - decreased_value) < 1e-9
    assert stored["selections"] == 21

    print("\nPASS: Non-positive reward decreases Q-value")
    print(
        f"Q-value: {previous_value:.6f} "
        f"-> {decreased_value:.6f}"
    )

    # Test 8: Contextual isolation.
    other_state = "cheerful|Rock"

    assert load_q_values(other_state) == {}

    update_song_value(
        other_state, "track_e", "Song E", 1
    )

    assert abs(
        load_q_values(other_state)["track_e"] - 0.575
    ) < 1e-9

    assert abs(
        load_q_values(state_key)["track_e"] - decreased_value
    ) < 1e-9

    print("\nPASS: Contextual isolation by mood and genre")

    # Test 9: Identical song names remain independent.
    same_name_state = "relaxing|Romantic"

    update_song_value(
        same_name_state, "stay_001", "Stay", 1
    )

    update_song_value(
        same_name_state, "stay_002", "Stay", 0
    )

    same_name_values = load_q_values(same_name_state)

    assert len(same_name_values) == 2
    assert abs(same_name_values["stay_001"] - 0.575) < 1e-9
    assert abs(same_name_values["stay_002"] - 0.425) < 1e-9

    assert q_collection.count_documents({
        "state_key": same_name_state,
        "song_name": "Stay"
    }) == 2

    print("\nPASS: Identical song names have independent records")
    print(f"Stay (stay_001): {same_name_values['stay_001']:.3f}")
    print(f"Stay (stay_002): {same_name_values['stay_002']:.3f}")

    # Test 10: Ranking identical names using persisted IDs.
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

    with patch("random.random", return_value=0.99):
        selected = select_songs(
            same_name_songs, same_name_state, count=2
        )

    assert [s["track_id"] for s in selected] == [
        "stay_001", "stay_002"
    ]

    print("\nPASS: Identical names ranked using independent Q-values")

    # Test 11: Legacy records are preserved but ignored.
    legacy_record = {
        "state_key": state_key,
        "song_name": "Legacy Song",
        "q_value": 0.99,
        "selections": 10
    }

    legacy_id = q_collection.insert_one(
        legacy_record
    ).inserted_id

    loaded_values = load_q_values(state_key)

    assert "Legacy Song" not in loaded_values
    assert len(loaded_values) == 5

    stored_legacy = q_collection.find_one({
        "_id": legacy_id
    })

    assert stored_legacy["q_value"] == 0.99
    assert stored_legacy["selections"] == 10

    print("\nPASS: Legacy records preserved and excluded from ranking")

    # Test 12: Invalid track IDs cannot create Q-value records.
    count_before = q_collection.count_documents({})

    for invalid_id in [None, "", "   ", 123]:
        try:
            update_song_value(
                state_key,
                invalid_id,
                "Invalid track",
                1
            )

        except ValueError:
            pass

        else:
            raise AssertionError(
                f"Invalid track ID accepted: {invalid_id!r}"
            )

    assert q_collection.count_documents({}) == count_before

    print("\nPASS: Invalid track IDs rejected without database writes")

    print("\n===== ALL 12 TRACK-ID INTEGRATION TESTS PASSED =====")

finally:
    # Remove only the temporary database created for this test.
    client.drop_database(database_name)
    client.close()

    print(f"\nTemporary database removed: {database_name}")
    print("Existing application databases were not modified.")
