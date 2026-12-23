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
 

## How to run
 
1. **Python**: `pip install librosa numpy pandas`, then
   `python features.py <track.wav>` → `python boredom.py`
   This produces `engagement.csv` (columns: `frame, time, engagement`).
2. **GAN**: open the notebook in Google Colab (GPU runtime), upload `frames.csv` and `engagement.csv`, run all cells. This produces `gan.mov`.
3. **TouchDesigner** (tested with build 2025.33230):
   - Open the `.toe` file.
   - Set the file paths of the audio file (Audio File In), `engagement.csv` (Table DAT `eng_table`) and the GAN video (Movie File In).
   - Set the timeline to 30 fps and press play. `eng_switch` selects the engagement source: index `0` = manual constant, `1` = CSV.
 
## Notes
 
- **Version control:** we agreed beforehand to split the work by layer, so most of the development happened on separate local devices without version control. This repository contains the final versions of each layer; it does not contain the full development history.
- **Offline only:** the GAN cannot render in real time on our hardware, so the system works on a track chosen in advance.
- **Credits:** the TouchDesigner network builds on Pao Olea's tutorials [TD Drop #01] Stars and [TD Drop #09] Reactive Texture. The pretrained StyleGAN models are listed in the report.
