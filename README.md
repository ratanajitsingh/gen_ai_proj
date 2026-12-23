# Musicolour, now
*Exploring boredom and attentiveness in a multi-layered audiovisual system*

Generative AI 2026

*Ajit Ratan Singh, Lidia Dobre*

A modern take on Gordon Pask's Musicolour (1953): a system whose visuals respond to music depending on how "bored" or "engaged" it is. Engagement is modelled from musical novelty and acts as a master parameter for all layers.

## Pipeline
 
The system is split into three layers by timescale. They are joined offline through files, all indexed per video frame at 30 fps.
 
| Layer | What it does | Output |
|---|---|---|
| **Python** (slow) | Extracts audio features and models engagement from novelty per bar, interpolated per frame | `frames.csv`, `bars.csv`, `engagement.csv` |
| **GAN** (slow) | Renders a StyleGAN latent walk steered by engagement and audio (Google Colab, T4 GPU) | `gan.mov` (HAP), `colour.csv` |
| **TouchDesigner** (fast) | Plays the track, engagement curve and GAN video in sync, adding audio-reactive effects scaled by engagement | real-time visuals / recordings |
 
## Repository structure
 
| File / folder | Layer | Description |
|---|---|---|
| `features.py` | Python | Audio feature extraction (band energies, kicks, chroma, bar summaries) |
| `boredom.py` | Python | Novelty-based boredom model; turns bar features into an engagement curve |
| `frames.csv` | Python (output) | Audio features per video frame (30 fps) |
| `bars.csv` | Python (output) | Feature summary per bar |
| `engagement.csv` | Python (output) | Engagement per frame (`frame, time, engagement`), the master parameter |
| `features.png` | Python (output) | Plot of the extracted features for the test track |
| `boredom.png` | Python (output) | Plot of novelty and the resulting engagement curve |
| `GAN_layer.ipynb` | GAN | Colab notebook for the engagement-steered StyleGAN latent walk and HAP export |
| `TouchDesigner/` | TouchDesigner | Project file (`.toe`) and assets for the fast, audio-reactive layer |
| `Demo & evaluation videos/` | Output | Recordings of the system used as demos and in the user evaluation |
| ↳ `constant_cells_demoEVAL.mp4` | Evaluation (clip 1) | Control condition: engagement held constant (= 0.5), with the histology-cell GAN (BreCaHAD) as a low-opacity overlay |
| ↳ `maps_demo_EVAL.mp4` | Evaluation (clip 2) / demo | Full system synchronised with the engagement curve, using the Mapdreamer GAN |
| ↳ `faces_demo_eval.mp4` | Demo | Full system synchronised with the engagement curve, using the FFHQ faces GAN |
 
## Requirements
 
**Python layer**
- Python 3.9+
- `pip install librosa numpy pandas matplotlib`
 
**GAN layer**
- Google Colab with a GPU runtime (we used a T4)
- The notebook clones NVIDIA's StyleGAN3 repository and downloads the pretrained models (listed in the report)
- ffmpeg with the HAP encoder (available on Colab)
 
**TouchDesigner layer**
- TouchDesigner 2025 (tested with build 2025.33230, free non-commercial licence)
- Windows with an NVIDIA GPU (tested on a GTX 1050 Ti, driver 582.78). TouchDesigner requires driver 530 or newer
- A `.wav` or `.mp3` of the track (The Bells by Jeff Mills included)
 
## How to run
 
1. **Python**: run `python features.py` and then `python boredom.py` on your track.
   This produces `frames.csv`, `bars.csv` and `engagement.csv` (columns: `frame, time, engagement`).
2. **GAN**: open `GAN_layer.ipynb` in Google Colab with a GPU runtime, upload `frames.csv` and `engagement.csv`, and run all cells. Download the resulting `gan.mov`.
3. **TouchDesigner**: open the `.toe` file in `TouchDesigner/` and set the file paths of:
   - the track (Audio File In node),
   - `engagement.csv` (Table DAT `eng_table`, then press *Load*),
   - the GAN video (Movie File In node).
 
## How to use
 
- **Play:** set the timeline to 30 fps and press play. To loop a section, set *RStart*/*REnd* in frames (seconds × 30 + 1). For example, 0:38–1:05 is `1141`–`1951`.
- **Engagement source:** `eng_switch` selects where engagement comes from. Index `0` uses a manual constant (`engagement_manual`, 0–1), useful for testing a fixed mood. Index `1` uses `engagement.csv`.
- **GAN model:** `gan_select` chooses between the rendered GAN videos (0–3).
- 
## Notes
 
- **Version control:** we agreed beforehand to split the work by layer, so most of the development happened on separate local devices without version control. This repository collects the final versions of each layer; it does not contain the full development history.
- **Offline only:** the GAN cannot render in real time on our hardware, so the system works on a track chosen in advance.
- **Audio:** the test track (Jeff Mills – *The Bells*) is copyrighted and not included. Add your own copy, or use any other track.
- **Credits:** the TouchDesigner network builds on Pao Olea's tutorials [TD Drop #01] Stars and [TD Drop #09] Reactive Texture. The pretrained StyleGAN models are listed in the report.
 
## Milestones 
 
| Period | Milestone |
|---|---|
| Oct – early Nov 2026 | Concept and research on Musicolour and audio-reactive visuals; project proposal and presentation |
| Late Nov 2026 | Proposal feedback; design of the three-layer architecture with engagement as master parameter |
| Late Nov – early Dec 2026 | Python feature extraction and boredom model; first TouchDesigner audio-reactive layer |
| Early Dec 2026 | GAN latent walk with HAP export; engagement mechanics in TouchDesigner |
| Dec 2026 | Integration of all layers via `engagement.csv` and the GAN videos; demo recordings |
| Late Dec 2026 | User evaluation (online form) and report |

## Task allocation
We worked together on designing the conceptual model, doing research on technical approaches, designing the evaluation method and questionnaire.
Ratan was responsible for Python layer (features, boredom model) and GAN layer implementation.
Lidia was responsible for TouchDesigner layer and the final integration within TouchDesigner.
The report was written by both of us in different sections, with each of us reviewing the other's sections.
