
import runpy
from pathlib import Path
from unittest.mock import patch


class MockSpotify:

    def __init__(self, *args, **kwargs):
        pass

    def search(self, q, type="track", limit=10):
        tracks = [
            ("mock_track_001", "Stay", "Artist A"),
            ("mock_track_002", "Stay", "Artist B"),
            ("mock_track_003", "Peaceful Morning", "Artist C"),
            ("mock_track_004", "Calm Waves", "Artist D"),
            ("mock_track_005", "Evening Harmony", "Artist E"),
        ]

        return {
            "tracks": {
                "items": [
                    {
                        "id": track_id,
                        "name": name,
                        "artists": [{"name": artist}],
                        "external_urls": {
                            "spotify": (
                                "https://open.spotify.com/search/"
                                + name.replace(" ", "%20")
                            )
                        }
                    }
                    for track_id, name, artist in tracks[:limit]
                ]
            }
        }


class MockSpotifyCredentials:

    def __init__(self, *args, **kwargs):
        pass


app_path = Path(__file__).with_name("music_recommender.py")

with patch.dict(
    "os.environ",
    {
        "SPOTIFY_CLIENT_ID": "mock_client_id",
        "SPOTIFY_CLIENT_SECRET": "mock_client_secret",
        "MONGODB_URI": "mongodb://127.0.0.1:27017/",
        "MONGODB_DATABASE": "music_spotify_mock_test",
        "MODEL_PATH": "models/mock_spotify_model.joblib"
    }
):
    with patch("spotipy.Spotify", MockSpotify):
        with patch(
            "spotipy.oauth2.SpotifyClientCredentials",
            MockSpotifyCredentials
        ):
            runpy.run_path(
                str(app_path),
                run_name="__main__"
            )
