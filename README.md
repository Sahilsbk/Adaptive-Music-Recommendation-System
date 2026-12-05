# Adaptive Music Recommendation System

An adaptive music recommendation system that combines physiological inputs, supervised machine learning, and reinforcement learning through an epsilon-greedy contextual bandit to personalize music recommendations based on user feedback.

The system integrates heart-rate measurements, stress assessments, age, and genre preferences to generate mood-based music recommendations and continuously adapt track selection using after-listening feedback.

**Applied AI/ML · Reinforcement Learning · Recommender Systems · Digital Wellness · AI for Social Good**

## Project Motivation and Social Impact

Music is a powerful medium for emotional expression, relaxation, and psychological well-being. Music therapy is an established professional practice used in healthcare, rehabilitation, mental health support, and other therapeutic settings. Music listening also provides an accessible way for individuals to engage in everyday emotional regulation and relaxation.

However, the emotional response to music varies significantly across individuals, physiological conditions, personal preferences, and environmental contexts. Conventional music recommendation systems primarily focus on listening history, popularity, and engagement rather than an individual's current physiological and emotional state.

This project explores how artificial intelligence, physiological computing, and reinforcement learning can bridge this gap by creating a feedback-driven music recommendation system that adapts to an individual's changing needs.

Rather than optimizing recommendations solely for listening engagement, the system explores physiological and self-reported stress feedback as signals for adaptive personalization.

### Potential Real-World Applications

| Application | Potential Contribution |
|---|---|
| Mental Health and Emotional Well-being | Support personalized relaxation and everyday emotional regulation through music. |
| Student Wellness | Help students discover music suited to periods of academic pressure and stress. |
| Workplace Wellness | Enable context-aware music recommendations during demanding work schedules. |
| Wearable Technology | Explore the integration of physiological measurements with intelligent recommendation systems. |
| Healthcare and Rehabilitation Research | Provide an experimental foundation for investigating personalized music-based interventions under professional supervision. |
| Accessible Digital Wellness | Support manual physiological inputs, reducing dependence on wearable devices. |
| Personalized Music Discovery | Adapt recommendations using observed feedback rather than relying exclusively on historical listening preferences. |

### AI for Social Good

The broader vision of this project is to demonstrate how machine learning can be applied beyond conventional commercial recommendation objectives to address meaningful human-centered challenges.

By combining supervised learning, contextual bandit reinforcement learning, physiological data, and continuous feedback, the system explores an approach to intelligent recommendations that prioritizes individual well-being and personalization.

The long-term goal is to contribute toward accessible, adaptive, and human-centered digital wellness technologies that could complement existing approaches to emotional well-being and music-based interventions.

This application is an experimental research and engineering prototype inspired by music therapy principles. It is not a replacement for professional music therapy, medical diagnosis, or mental health treatment. Its potential wellness benefits require real-world user studies and clinical validation.

## Project Highlights

| Engineering result | Verified measurement |
|---|---:|
| Automated validation | 32/32 checks passed |
| Synthetic benchmark | 3,000 generated samples; 2,999 unique |
| Comparative evaluation | 5 classifiers; 5-fold stratified CV |
| Random Forest holdout accuracy | 66.17% (397/600) |
| Majority-class baseline | 33.33% |
| Random Forest mean single-sample inference | 2.543 ms |
| Target track selection after simulated learning | 3.5% → 85.2% |

Classification metrics are from a controlled synthetic benchmark, not real-world or clinical validation. Latencies are local measurements on Apple Silicon. Track selection frequency measures algorithm behavior, not user engagement.

## Key Features

- Google Fit OAuth integration for heart-rate retrieval, with manual input support.
- Stress assessment using the seven-item DASS-21 stress subscale and manually entered smartwatch stress measurements.
- Random Forest-based mood classification with a rule-based cold-start fallback.
- Spotify API integration for track discovery and music recommendations.
- Epsilon-greedy contextual bandit for adaptive, track-specific recommendation selection.
- Binary reward calculation using before- and after-listening physiological and stress measurements.
- MongoDB persistence for user feedback and learned track values.
- Automatic model retraining using self-reported mood labels.
- Stratified holdout evaluation and classification metrics.
- Persistent machine learning models using Joblib.
- Graceful fallback handling for unavailable APIs and database connections.
- Duplicate feedback submission prevention.

## System Architecture

![System Architecture](docs/architecture.png)

The system consists of five primary components:

1. **Input Processing:** Collects heart rate, age, stress measurements, genre preferences, and self-reported mood labels.
2. **Mood Prediction:** Uses a trained Random Forest classifier or a rule-based fallback to determine the recommendation mood.
3. **Recommendation Engine:** Retrieves Spotify tracks and selects recommendations using an epsilon-greedy contextual bandit.
4. **Feedback and Learning:** Calculates rewards from after-listening measurements and updates track-specific learned values.
5. **Persistence and Retraining:** Stores feedback in MongoDB, retrains the classification pipeline when sufficient valid data is available, and persists trained models.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| User Interface | Streamlit |
| Machine Learning | Scikit-learn, Random Forest |
| Adaptive Learning | Epsilon-greedy contextual bandit |
| Data Processing | Pandas, NumPy, SciPy |
| Database | MongoDB, PyMongo |
| Music Integration | Spotify Web API, Spotipy |
| Physiological Data | Google Fit API, OAuth 2.0 |
| Model Persistence | Joblib |
| Configuration | Python-dotenv |
| Testing | Python unittest.mock, MongoDB integration tests |
| Experimental evaluation | Stratified cross-validation, comparative classifier benchmarking |
| Visualization | Matplotlib |

## Machine Learning Pipeline

The supervised learning component predicts one of three recommendation mood categories:

- Relaxing
- Cheerful
- Soothing

### Input Features

| Feature | Description |
|---|---|
| `age` | User's age |
| `heart_rate_before` | Heart rate before listening |
| `stress_dass_before` | DASS-21 stress subscale score |
| `stress_watch_before` | Manually entered smartwatch stress score |

Self-reported mood is used as the supervised training label rather than an input feature. Post-listening measurements are used for reward computation, not as classifier inputs. This separates supervised mood learning from bandit reward learning.

### Feature Engineering and Validation

- DASS-21 stress subscale: seven responses scored 0–3, summed and multiplied by two (0–42).
- Stress normalization: the DASS score is mapped to 0–100 for comparison with manually entered smartwatch stress. The watch score is selected when the two normalized scores differ by at most 10 points; otherwise the normalized DASS score is used.
- The classifier retains the original DASS and smartwatch stress features separately.
- Training range checks: age 5–120, heart rate 1–220, DASS 0–42, watch stress 0–100. Invalid numeric values become missing values; rows with no usable features are excluded.
- Preprocessing is fitted inside the scikit-learn pipeline to avoid fitting imputation or scaling on held-out observations.

### Model Architecture

The classification pipeline consists of:

1. Numerical feature validation.
2. Missing-value imputation using the median.
3. Feature standardization using StandardScaler.
4. Random Forest classification.

The Random Forest configuration includes:

- 200 decision trees.
- Maximum tree depth of 8.
- Minimum samples per leaf of 2.
- Balanced class weights.
- Fixed random seed for reproducibility.

### Model Training and Evaluation

Model training is attempted after successful feedback submissions when at least 12 valid records and at least two supported mood classes with two or more records each are available. Training also requires a feasible stratified split. This is a minimum execution threshold, not evidence of statistical adequacy.

The training process includes:

- Validation of numerical feature ranges.
- Normalization of mood labels.
- Filtering unsupported training labels.
- Stratified 75:25 training and testing split.
- Holdout accuracy evaluation.
- Precision, recall, F1-score, and class support reporting.
- Model serialization using Joblib.

When a trained model is unavailable or prediction fails, the application uses a rule-based recommendation policy. The saved model can be reloaded across application sessions. Standardization provides a consistent preprocessing interface across classifiers; tree-based models do not inherently require feature scaling.

The application uses a 75:25 feedback-data holdout for retraining. The separate, larger synthetic benchmark below uses an 80:20 split and five-fold cross-validation; these are distinct evaluation workflows.

## Adaptive Recommendation Algorithm

The recommendation engine implements an epsilon-greedy contextual bandit to balance exploration and exploitation.

### Context and Actions

The recommendation context is defined by:

- Predicted mood.
- Preferred music genre.

Each candidate Spotify track is treated as an action and identified using its unique Spotify track ID.

Track-specific learned values are stored in MongoDB, allowing recommendations to adapt across application sessions.

### Exploration and Exploitation

The system uses an exploration probability of 0.20:

- **Exploration (20%):** Randomly selects an available candidate track.
- **Exploitation (80%):** Selects an available candidate track with the highest learned value.

Previously unseen tracks receive an initial value of 0.5.

Duplicate track IDs are excluded from the recommendation list.

### Reward Function

After listening, users provide updated heart-rate and stress measurements.

A binary reward is calculated:

- Reward = 1 when both heart rate and selected stress score decrease.
- Reward = 0 otherwise.

This reward is a simplified personalization heuristic and is not a clinically validated measure of therapeutic effectiveness.

### Value Update Rule

The learned track value is updated using:

$$
Q_{new}(s,a) = Q_{old}(s,a) + \alpha [r-Q_{old}(s,a)]
$$

Where:

- `s` represents the mood and genre context.
- `a` represents the selected Spotify track.
- `r` represents the observed binary reward.
- `alpha = 0.15` is the learning rate.

This implementation uses contextual bandit learning rather than full temporal-difference Q-learning.

Spotify search-link fallbacks are excluded from track-level learning because they do not represent uniquely identified tracks.

The algorithm is a tabular, context-conditioned action-value estimator: each mood/genre/track combination maintains its own exponentially weighted estimate of immediate reward. It does not use a neural policy, a transition model, discounted future returns, or a Bellman update. Candidate tracks are retrieved from Spotify before ranking, and selected without replacement. This separates candidate generation from adaptive ranking.

## Database Design

MongoDB stores application data in two primary collections.

### Feedback Collection

Stores information including:

- Before- and after-listening heart-rate measurements.
- Before- and after-listening stress measurements.
- Age and genre preference.
- Self-reported and predicted mood.
- Selected track ID, song name, and artist.
- Binary reward.
- Updated track value, when applicable.
- Feedback timestamp.

### Song Values Collection

Stores track-specific learned values:

| Field | Description |
|---|---|
| `state_key` | Mood and genre context |
| `track_id` | Unique Spotify track identifier |
| `song_name` | Track display name |
| `q_value` | Learned recommendation value |
| `selections` | Number of recorded learning updates |

Using unique track IDs prevents different songs with identical names from sharing learned values.

## Reliability and Engineering Design

- **Cold start:** rule-based mood inference and a default track value of 0.5 allow recommendations before training data exists.
- **API degradation:** manual heart-rate entry and Spotify search-link fallback support operation without live external credentials.
- **Database recovery:** connection checks and an in-app retry allow recovery without restarting Streamlit; a failed feedback insert does not trigger learning or retraining.
- **Session state:** preserves recommendation and feedback status across reruns and prevents repeated submission of the same recommendation within the session.
- **Identity isolation:** track IDs distinguish recordings with identical display names; context keys isolate learned values by mood and genre.
- **Configuration isolation:** environment variables configure credentials, database names and model paths; mock demonstrations and integration tests use separate data stores.

Feedback insertion and subsequent value updates are separate database operations, not a single atomic transaction. The current implementation is intended for local experimentation, not concurrent production workloads.

## Installation and Setup

### Prerequisites

- Python 3.11
- MongoDB
- Git
- Spotify developer credentials (optional)
- Google Fit OAuth credentials (optional)

### 1. Clone the Repository

Clone this repository using its GitHub URL and navigate into the project directory.

### 2. Create a Virtual Environment

macOS/Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a local `.env` file using the provided configuration template.

macOS/Linux:

```bash
cp .env.example .env
```

Windows:

```powershell
Copy-Item .env.example .env
```

Available configuration variables:

| Variable | Purpose |
|---|---|
| `SPOTIFY_CLIENT_ID` | Spotify application client ID |
| `SPOTIFY_CLIENT_SECRET` | Spotify application client secret |
| `MONGODB_URI` | MongoDB connection URI |
| `MONGODB_DATABASE` | Application database name |
| `GOOGLE_CLIENT_SECRET_FILE` | Google OAuth credentials file |
| `GOOGLE_REDIRECT_URI` | OAuth callback URI |
| `MODEL_PATH` | Trained model storage path |

Never commit actual credentials or authentication tokens to version control.

### 5. Start MongoDB

Ensure a local MongoDB instance is running.

The default connection URI is:

```text
mongodb://localhost:27017/
```

Verify the connection using:

```bash
mongosh --eval 'db.adminCommand({ping: 1})'
```

### 6. Run the Application

```bash
python -m streamlit run music_recommender.py
```

Open the local URL displayed in the terminal.

The application supports manual heart-rate input and Spotify search-link recommendations without external API credentials.

## Mock Spotify Demonstration

A mock Spotify integration is included to demonstrate track retrieval, recommendation selection, feedback submission, and track-specific learning without requiring live Spotify API credentials.

Run:

```bash
python -m streamlit run demo_mock_spotify.py
```

The demonstration uses simulated Spotify tracks and a separate MongoDB database and model path to avoid modifying the default application data.

## Testing and Validation

The project includes 32 automated checks covering recommendation logic, database integration, and machine learning behavior.

| Test Suite | Tests Passed |
|---|---:|
| Contextual Bandit Tests | 8/8 |
| MongoDB Integration Tests | 12/12 |
| Machine Learning Tests | 12/12 |
| **Total** | **32/32** |

### Run Automated Tests

```bash
python test_bandit.py
python test_bandit_integration.py
python test_model.py
```

MongoDB must be running for the database integration tests.

### Validated Behaviors

- Exploration and exploitation behavior.
- Recommendation count and duplicate prevention.
- Track-ID-based recommendation ranking.
- Positive and non-positive reward updates.
- Persistence of learned recommendation values.
- Context isolation by mood and genre.
- Independent learning for tracks with identical names.
- Exclusion of fallback links from track-level learning.
- Training data validation.
- Minimum training data and class diversity requirements.
- Random Forest training and model persistence.
- Saved model reloading and inference.

### Simulated Learning Experiment

A controlled MongoDB integration experiment measured how repeated positive rewards influence recommendation selection.

| Metric | Before Learning | After Learning |
|---|---:|---:|
| Target track learned value | 0.100 | 0.965 |
| Target track selection frequency | 3.5% | 85.2% |

The experiment demonstrates that persisted reward updates influence subsequent recommendation selection.

These results were obtained using controlled synthetic tracks and simulated feedback. They do not represent real-world user engagement or clinical effectiveness.

## Machine Learning Benchmark

### Dataset and experimental design

The reproducible generator creates 3,000 synthetic observations (1,000 per mood) with fixed seed 42. Age is sampled independently, while heart rate and the two stress features are generated using overlapping hypothetical class-conditioned distributions and correlated stress measurements. These distributions are engineering assumptions, not estimates from clinical or wearable datasets.

| Dataset stage | Samples |
|---|---:|
| Generated | 3,000 |
| Duplicate feature vectors removed | 1 |
| Conflicting-label rows removed | 0 |
| Unique observations | 2,999 |
| Stratified training partition | 2,399 |
| Stratified holdout partition | 600 (200 per class) |

All classifiers use identical partitions. Conflicting labels for identical inputs are excluded and duplicate feature vectors removed before splitting. Five-fold stratified cross-validation is performed only on the training partition. Median imputation and standardization are fitted within each fold. The holdout is reserved for final evaluation; no hyperparameter tuning is performed on it. Exact duplicate-input overlap is checked explicitly; this does not establish independence across real users or generalization beyond the generator.

### Classification performance

| Model | CV accuracy (%) | CV SD (pp) | CV macro F1 (%) | Holdout accuracy (%) | Macro precision (%) | Macro recall (%) | Macro F1 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority Class Baseline | 33.35 | 0.03 | 16.67 | 33.33 | 11.11 | 33.33 | 16.67 |
| Gaussian Naive Bayes | 69.32 | 1.26 | 68.87 | **67.83** | 67.06 | 67.83 | 67.29 |
| Logistic Regression | **69.65** | 2.02 | 69.54 | 67.67 | 67.23 | 67.67 | **67.41** |
| Decision Tree | 65.11 | 3.11 | 64.80 | 65.50 | 64.41 | 65.50 | 64.67 |
| Random Forest | 68.95 | 2.75 | 68.76 | 66.17 | 65.54 | 66.17 | 65.77 |

![Classifier accuracy comparison](docs/benchmarks/model_accuracy.png)

![Macro precision, recall and F1 comparison](docs/benchmarks/classification_metrics.png)

Random Forest achieves a 32.83 percentage-point improvement over the majority baseline using unrounded accuracies. Gaussian Naive Bayes has the highest holdout accuracy, while Logistic Regression has the highest holdout macro F1. Random Forest remains the implemented application model; this experiment does not establish that it is superior to simpler alternatives. The similar scores suggest that feature overlap may constrain classification under the chosen generator.

### Class-level error analysis

![Random Forest confusion matrix](docs/benchmarks/confusion_matrix.png)

| Mood | Precision (%) | Recall (%) | F1 (%) | Support |
|---|---:|---:|---:|---:|
| Cheerful | 70.05 | 76.00 | 72.90 | 200 |
| Relaxing | 75.74 | 76.50 | 76.12 | 200 |
| Soothing | 50.83 | 46.00 | 48.29 | 200 |

The model correctly classifies 397 of 600 observations. Soothing is the most challenging category: 108 of its 200 samples are classified as cheerful or relaxing. This is consistent with the overlapping synthetic distributions and motivates richer contextual features and real-world evaluation.

### Computational performance

| Model | Training (ms) | Single inference (ms) | 600-sample batch (ms) | Serialized size (KB) |
|---|---:|---:|---:|---:|
| Majority Class Baseline | 1.429 | 0.244 | 0.258 | 1.38 |
| Gaussian Naive Bayes | 1.939 | 0.277 | 0.298 | 1.74 |
| Logistic Regression | 3.712 | 0.264 | 0.284 | 1.73 |
| Decision Tree | 4.824 | 0.276 | 0.300 | 29.26 |
| Random Forest | 226.140 | 2.543 | 7.116 | 4858.31 |

![Training time comparison](docs/benchmarks/training_time.png)

![Inference latency comparison](docs/benchmarks/inference_latency.png)

Measurements are from a local Apple Silicon run using Python 3.11, NumPy 1.26.4 and scikit-learn 1.6.1. Training time measures fitting on the 2,399 training samples; inference timings are averages over repeated warmed predictions (500 single-sample and 20 batch calls). Serialized size is measured using pickle. These are model-pipeline timings, not end-to-end application or API response times. Hardware and runtime conditions affect timing.

### Adaptive recommendation experiment

![Contextual bandit learning experiment](docs/benchmarks/bandit_learning.png)

In the controlled MongoDB integration test, repeated positive rewards increased the target track value from 0.100 to 0.965116 and its observed selection frequency from 3.5% to 85.2% (approximately 24.34 times the initial frequency). A subsequent non-positive reward reduced the value to 0.820349. This verifies both positive and negative value updates and the effect of persisted learning on ranking. It does not measure real-user satisfaction or therapeutic benefit.

### Reproduce the benchmark

From the repository root, with dependencies installed:

```bash
python generate_synthetic_dataset.py
python benchmark_synthetic.py
python plot_benchmarks.py
```

The generator writes `data/synthetic_mood_data.csv`. The benchmark exports classifier metrics, Random Forest confusion matrix and individual synthetic holdout predictions to `docs/benchmarks/`. The plotting script reads those CSVs and uses recorded bandit integration measurements for the adaptive learning chart. These scripts do not modify application databases or trained application models. The benchmark was rerun after resolving a NumPy numerical warning; all classification metrics were reproduced and all 32 automated checks passed with the pinned dependency version.

## Project Structure

```text
.
├── docs/
│   ├── architecture.drawio
│   ├── architecture.png
│   └── benchmarks/
│       ├── synthetic_model_results.csv
│       ├── random_forest_confusion_matrix.csv
│       ├── random_forest_predictions.csv
│       ├── model_accuracy.png
│       ├── classification_metrics.png
│       ├── confusion_matrix.png
│       ├── training_time.png
│       ├── inference_latency.png
│       └── bandit_learning.png
├── data/
│   └── synthetic_mood_data.csv  # generated by script
├── generate_synthetic_dataset.py
├── benchmark_synthetic.py
├── plot_benchmarks.py
├── benchmark_models.py
├── music_recommender.py
├── demo_mock_spotify.py
├── test_bandit.py
├── test_bandit_integration.py
├── test_model.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Responsible AI and Ethical Considerations

The development of AI-powered wellness systems requires careful consideration of privacy, reliability, accessibility, and the limitations of automated decision-making.

- **Human-centered design:** Recommendations are intended to support individual preferences and well-being rather than maximize platform engagement.
- **User autonomy:** Users retain control over genre preferences, track selection, physiological inputs, and feedback submission.
- **Data privacy:** The repository's `.gitignore` is configured to exclude credentials, authentication tokens, local database files, and trained model artifacts. Production deployment would require additional privacy and security safeguards.
- **Accessibility:** Manual input and API fallback mechanisms reduce dependence on external services and wearable hardware.
- **Transparency:** The recommendation algorithm, reward function, model configuration, evaluation methodology, and experimental limitations are documented.
- **Responsible evaluation:** Synthetic benchmark results are explicitly distinguished from real-world performance and clinical effectiveness.
- **Non-clinical positioning:** Physiological measurements and stress scores are treated as experimental personalization signals rather than medical diagnoses.
- **Fairness and generalization:** Future evaluation should investigate performance across diverse populations, age groups, physiological characteristics, and musical preferences.

The project aims to demonstrate responsible applications of machine learning while recognizing the importance of human oversight, informed consent, data protection, and evidence-based validation in health-related technologies.

## Current Limitations

- Live Spotify functionality depends on valid developer credentials and applicable Spotify API access requirements.
- Google Fit integration depends on OAuth configuration and continued API availability.
- Live external API integrations were not revalidated during the latest testing cycle.
- Smartwatch stress measurements are entered manually.
- The DASS-21 stress subscale is used as an experimental input rather than a clinical diagnostic instrument.
- The binary reward function is a simplified heuristic.
- Model evaluation relies on simulated feedback and a synthetic generator; no real-world generalization, user-level validation or clinical efficacy has been established.
- The DASS-21 stress subscale ordinarily assesses symptoms over the preceding week; its use before and after listening here is experimental and does not validate short-term stress changes.
- Google Fit retrieval uses recent historical heart-rate data and may not reflect an instantaneous reading; token refresh and OAuth session security require further work.
- The application is designed for local experimentation rather than production-scale concurrent deployment.
- The contextual bandit does not model long-term sequential rewards.

## Future Improvements

- Collect larger and more diverse real-world feedback datasets.
- Introduce user-specific recommendation profiles.
- Incorporate additional contextual and music-related features.
- Evaluate alternative contextual bandit algorithms.
- Improve authentication and session management.
- Implement atomic learning updates and database indexing for concurrent usage.
- Introduce automated CI testing and containerized deployment.
- Evaluate recommendation quality through controlled user studies.

## Disclaimer

This project is intended for educational and experimental purposes. It is not a medical device, diagnostic tool, or clinically validated mental health intervention.

## Developer

**Sahil Santosh Khebde**

MS Computer Science — University of Florida

Developer and maintainer of this enhanced implementation,
including the machine learning pipeline, contextual bandit,
track-level personalization, automated testing, performance
benchmarking, and application reliability improvements.

[LinkedIn](https://www.linkedin.com/in/sahil-khebde-b48985272)
