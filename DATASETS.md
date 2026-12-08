# Datasets and Video Download

StreamMT-Bench does **not** redistribute any video. The annotation files in `data/` reference videos from nine public
source datasets. This document explains how to obtain exactly the videos we use, under each source's own terms.

## Contents of `data/`

| File | Content |
|---|---|
| `data/streammt_bench.json` | Main split: 817 dialogues, 3,286 turns, 548 videos (all longer than 20 minutes). |
| `data/streammt_bench_visual_only.json` | Visual-only split: 906 dialogues, 3,408 turns, 558 videos. |
| `data/video_manifest.json` | One entry per video used by either split (706 videos in total; 400 are shared by both splits). |
| `data/gt_atomic_facts/gt_atomic_facts_<split>.jsonl` | Reference-answer atomic facts used for scoring (one record per turn; 3,286 and 3,408 records). Copy them to `work/eval/` to skip the reference decomposition step. |

Each dialogue has the fields `id`, `video_id`, `video_duration` (seconds, as used during annotation), `num_turns` and
`dialogue` (list of `{turn, q, a, timestamp}`; `timestamp` is the second of the video at which the question is asked).
A handful of answers quote on-screen or spoken Chinese/Japanese text verbatim next to its English translation; those
characters are stored as standard JSON `\uXXXX` escapes and decode normally with any JSON parser.

Each manifest entry has:

- `video_id`: the ID used in the annotation files.
- `source`: one of the nine source datasets below.
- `source_key`: everything needed to fetch the video (YouTube ID, Hugging Face repo + revision + path, archive name +
  member path, archive.org identifier, AMI meeting ID + camera, or SoccerNet league/season/game).
- `relative_path`: canonical location under your videos root, e.g. `YTSeg/0017zNe7obo.mp4`.
- `duration_sec`, `reference_size_bytes`: container duration and file size measured with `ffprobe` on the copies used to
  build the benchmark (used by `verify_videos.py`).
- `category`, `perspective`: content type and viewpoint (as in the paper's statistics figure).
- `splits` (`main` and/or `visual_only`) and `num_dialogues` per split.
- AMI only: `audio_relative_path`, `audio_duration_sec`, `audio_reference_size_bytes` (see the AMI section).

## Summary

Counts are numbers of videos. "Union" is the number of distinct videos you need for both splits.
Sizes are those of our reference copies (union of both splits).

| Source | Main | Visual-only | Union | Size (GB) | Access | Download script |
|---|---:|---:|---:|---:|---|---|
| Video-MME | 80 | 96 | 107 | 30.7 | HF `lmms-lab/Video-MME` (zip chunks) | `download_videomme.py` |
| MLVU | 25 | 23 | 31 | 18.5 | HF `MLVU/MVLU` (gated, per file) | `download_mlvu.py` |
| VideoEval-Pro | 82 | 81 | 102 | 34.0 | HF `TIGER-Lab/VideoEval-Pro` (split tar.gz) | `download_videoevalpro.py` |
| RTV-Bench | 33 | 33 | 40 | 15.1 | HF `xunsh/RTV-Bench` (per file) | `download_rtvbench.py` |
| Video-MMMU | 3 | 2 | 3 | 0.6 | HF `lmms-lab/VideoMMMU` (gated, zip per discipline) | `download_videommmu.py` |
| YTSeg | 196 | 222 | 256 | 29.3 | YouTube (yt-dlp) | `download_ytseg.py` |
| AMI Meeting Corpus | 26 | 19 | 36 | 3.8 (+3.2 audio) | Official AMI mirror (HTTP) | `download_ami.py` |
| SoccerNet | 61 | 40 | 74 | 27.4 | SoccerNet pip downloader (NDA) | `download_soccernet.py` |
| Prelinger Archives | 42 | 42 | 57 | 8.1 | HF `davanstrien/prelinger-archives-open` (per file) | `download_prelinger.py` |
| **Total** | **548** | **558** | **706** | **167.4** | | `download_all.sh` |

The main split alone needs about 132 GB. Temporary downloads (zip chunks, tar parts, SoccerNet halves) are kept in
`<videos-root>/_staging/` one archive at a time (about 5 GB for a Video-MME chunk) and are deleted after extraction
unless you pass `--keep-archives` (`--keep-halves` for SoccerNet).

## Quick start

```bash
pip install -U huggingface_hub yt-dlp SoccerNet   # plus ffmpeg/ffprobe on your PATH
huggingface-cli login                             # needed for the gated MLVU and Video-MMMU repos

export YT_COOKIES=/path/to/your_youtube_cookies.txt   # optional, see "Missing YouTube videos"
export SOCCERNET_PASSWORD=...                         # your own password after signing the SoccerNet NDA
bash scripts/download/download_all.sh --videos-root videos            # add --split main to fetch only the main split
```

`download_all.sh` runs the nine per-source scripts, then `build_video_map.py` (writes `work/video_map.json`,
`{video_id: absolute path}`, used by the evaluation code) and `verify_videos.py` (presence + duration check, report in
`work/verify_report.json`). Restrict it to some sources with e.g. `SOURCES="ytseg ami" bash scripts/download/download_all.sh`.

All scripts in `scripts/download/`:

- read `data/video_manifest.json` and write to `<videos-root>/<relative_path>` (default videos root: `videos/` in the
  package root);
- accept `--videos-root`, `--split {main,visual_only,all}`, `--ids ID [ID ...]` (or a file with one ID per line),
  `--limit N` and `--dry-run` (print the plan without downloading);
- skip files that already exist, so an interrupted run can simply be restarted;
- for Hugging Face sources, default to the repository revision we used (`hf_revision` in the manifest); pass
  `--revision main` to use the latest revision instead.

### Already have a full copy of a source dataset?

Use `select_videos.py` to link (default), copy or hard-link only the needed files into the canonical layout:

```bash
python scripts/download/select_videos.py --source Video-MME --source-dir /path/to/Video-MME            # symlinks
python scripts/download/select_videos.py --source ami --source-dir /path/to/AMI --mode copy
python scripts/download/select_videos.py --source SoccerNet --source-dir /path/to/SoccerNet           # merges halves if needed
python scripts/download/select_videos.py --source all --source-dir /path/to/parent_of_all_datasets
```

It matches the original repository/archive sub-path first and falls back to the file name anywhere under
`--source-dir`. Then run `build_video_map.py` and `verify_videos.py`.

## Per-source instructions

### Video-MME

- **What**: long-video QA benchmark built from YouTube videos (short/medium/long subsets). We use 107 long videos.
- **Terms**: research use only, following the Video-MME terms of use (see the dataset card of `lmms-lab/Video-MME` and
  the Video-MME project page). Copyright of the videos remains with their owners.
- **How it is packaged**: 20 zip chunks `videos_chunked_01.zip` ... `videos_chunked_20.zip` (about 5 GB each), each
  containing `data/<youtube_id>.mp4`. The manifest records the chunk of every video (`source_key.archive`).
- **Command**:
  ```bash
  python scripts/download/download_videomme.py --videos-root videos
  ```
  Downloads only the chunks that contain a missing video (our videos happen to be spread over all 20 chunks), extracts
  the needed files to `Video-MME/<id>.mp4`, and deletes each chunk afterwards.
- **Alternative**: `--from-youtube` fetches the same YouTube IDs with yt-dlp (accepts the YouTube options below). The
  encodes differ from the Hugging Face copy, so durations may differ slightly, and some videos may be unavailable.

### MLVU

- **What**: Multi-task Long Video Understanding benchmark (dev set). We use 31 videos from the `2_needle`, `4_count`,
  `5_order`, `6_anomaly_reco` and `8_sub_scene` tasks.
- **Terms**: CC BY-NC-SA 4.0, research only; **gated** on Hugging Face: open https://huggingface.co/datasets/MLVU/MVLU,
  accept the conditions, and log in with `huggingface-cli login` (or set `HF_TOKEN`).
- **Command**: `python scripts/download/download_mlvu.py` (per-file download of `MLVU/video/<task>/<file>.mp4`, saved as
  `MLVU/<task>/<file>.mp4`).

### VideoEval-Pro

- **What**: open-ended long-video QA benchmark whose videos are taken from Video-MME, MLVU, LVBench and LongVideoBench.
  We use 102 of its videos (stored in its `videos_filtered/` folder). 83 have YouTube IDs as names (36 of these are also
  in Video-MME; the manifest lists the matching Video-MME chunk under `also_in_video_mme`), and 19 are MLVU-style files
  (`count_*`, `needle_*`, `ego_*`, `test_count_*`).
- **Terms**: see the `TIGER-Lab/VideoEval-Pro` dataset card; the videos keep the terms of their original benchmarks.
- **How it is packaged**: one tar.gz split into parts `videos/videos_part_XX.tar.gz` that must be concatenated in order.
- **Command**:
  ```bash
  python scripts/download/download_videoevalpro.py --videos-root videos
  ```
  The script streams the parts in order (downloading one part at a time and deleting it after it has been read),
  extracts only the needed files to `VideoEval-Pro/<id>.mp4`, and stops as soon as all of them have been found. In the
  worst case all parts are streamed once.
  If you already downloaded the parts: `--parts-dir /path/to/videos`.
  With `--from-youtube`, the 83 YouTube-ID videos are fetched with yt-dlp instead (the 19 others still need the archive).

### RTV-Bench

- **What**: real-time video analysis benchmark. We use 40 long driving-camera videos (`videos/driving_cam/`).
- **Terms**: MIT license according to the `xunsh/RTV-Bench` dataset card.
- **Command**: `python scripts/download/download_rtvbench.py` (per file; saved as `RTV-Bench/driving_cam/<file>.mp4`).

### Video-MMMU

- **What**: knowledge-acquisition benchmark of lecture videos. We use 3 videos (2 in `Medicine.zip`, 1 in
  `Engineering.zip`).
- **Terms**: CC BY-NC-SA 4.0; **gated** on Hugging Face (accept the terms on the `lmms-lab/VideoMMMU` page and log in).
- **Command**: `python scripts/download/download_videommmu.py` (downloads only the two zips, extracts the three files to
  `VideoMMMU/<Discipline>/<file>.mp4`).

### YTSeg

- **What**: YouTube video segmentation dataset (transcripts and chapter boundaries; Hugging Face `retkowski/ytseg`).
  Only video IDs are distributed, so the videos must be fetched from YouTube. We use 256 videos (228 from its train
  split, 17 validation, 11 test; recorded as `ytseg_split`).
- **Terms**: see the `retkowski/ytseg` dataset card for the annotation license; the videos belong to their YouTube
  owners and are subject to the YouTube Terms of Service. Download only for research purposes.
- **Command**:
  ```bash
  python scripts/download/download_ytseg.py --videos-root videos [--cookies your_cookies.txt | --cookies-from-browser firefox]
  ```
  The default format (`best[ext=mp4]`, i.e. a single progressive MP4 with audio, as in our original download) falls
  back to merging the best MP4 video + M4A audio; change it with `--format`. Videos are saved as `YTSeg/<id>.mp4`.
  `--sleep` (default 2 s) spaces out requests.

### AMI Meeting Corpus

- **What**: 100 hours of recorded meetings with multiple cameras and microphones. We use 36 meeting videos, each a
  single camera view (`video_id = <meeting>_<camera>`): 19 `Corner`, 9 `C`, 5 `Overview2`, 2 `Overview1`,
  1 `Overview3` (when building the benchmark we took the first available view in the order Corner, C, Overview1-3).
- **Terms**: CC BY 4.0 (https://groups.inf.ed.ac.uk/ami/corpus/); please cite the AMI corpus.
- **Audio**: the AMI `.avi` files have **no usable audio track**. The speech used by StreamMT-Bench (ASR during
  construction and audio input during evaluation) is the meeting's headset mix, `<meeting>.Mix-Headset.wav` on the
  mirror. It is stored next to the videos folder as `AMI_Corpus/audio/<meeting>.wav` (manifest field
  `audio_relative_path`), which is the layout the construction code expects (it looks for
  `<videos folder>/../audio/<meeting>.wav`). For the evaluation runners, set
  `STREAMCHAT_AMI_AUDIO_ROOT=<videos-root>/AMI_Corpus/audio`.
- **Command**:
  ```bash
  python scripts/download/download_ami.py --videos-root videos        # videos + Mix-Headset audio
  ```
  Videos come from `https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/<meeting>/video/<meeting>.<camera>.avi`
  and are saved as `AMI_Corpus/videos/<meeting>_<camera>.avi`; audio comes from
  `.../amicorpus/<meeting>/audio/<meeting>.Mix-Headset.wav`. Use `--audio-only` / `--no-audio` to fetch one part only,
  and `--base-url http://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus` if HTTPS fails. `verify_videos.py` also
  checks the audio files.

### SoccerNet

- **What**: broadcast videos of 500 full soccer games (European leagues, 2014-2017). We use 74 full matches.
- **Terms**: the videos are only available after signing the **SoccerNet NDA** at https://www.soccer-net.org/data;
  you then receive a password. Use your own password; never share or commit it.
- **Post-processing**: SoccerNet provides each game as two halves (`1_224p.mkv`, `2_224p.mkv`, 224p). StreamMT-Bench
  uses the full match: the two halves are concatenated with the ffmpeg concat demuxer and stream copy (no re-encoding),
  half 1 then half 2, into `SoccerNet/<league>/<season>/<game>.mkv`.
- **Command**:
  ```bash
  pip install SoccerNet
  export SOCCERNET_PASSWORD=...           # your own NDA password
  python scripts/download/download_soccernet.py --videos-root videos
  ```
  For each needed game the script downloads only the two 224p halves (via `SoccerNetDownloader.downloadGame`), merges
  them, and deletes the halves it downloaded (`--keep-halves` keeps them). If you already have the halves, e.g. from
  `SoccerNetDownloader(...).downloadGames(files=["1_224p.mkv", "2_224p.mkv"], split=["train", "valid", "test", "challenge"])`,
  run `download_soccernet.py --raw-dir /path/to/SoccerNet --merge-only` or `select_videos.py --source SoccerNet`.
  If stream-copy concatenation fails on your ffmpeg build, add `--reencode`.

### Prelinger Archives

- **What**: historical ephemeral films (advertising, educational, industrial, amateur) from the Prelinger Archives on the
  Internet Archive. We use 57 films from the open-license subset on Hugging Face.
- **Terms**: each film is Public Domain, CC0, CC BY or CC BY-SA (no non-commercial licenses); the per-video license is
  in `source_key.license_type`. Give attribution for CC BY / CC BY-SA films.
- **Command**: `python scripts/download/download_prelinger.py` (per-file download of `data/<id>.mp4`, saved as
  `PrelingerArchives/<id>.mp4`). With `--from-archive-org`, each film is fetched from archive.org using
  `source_key.archive_org_identifier` (the largest MP4 derivative of the item; the encoding may differ from the HF copy).

## Verification

```bash
python scripts/download/build_video_map.py --videos-root videos      # -> work/video_map.json (+ work/missing_videos.txt)
python scripts/download/verify_videos.py   --videos-root videos      # -> work/verify_report.json
```

`verify_videos.py` accepts a video if `|duration - duration_sec| <= max(5 s, 2% of duration_sec)` (tune with
`--tol-sec` / `--tol-frac`); `--dry-run` only checks presence. Note that `video_duration` in the dialogue files is
the duration used during annotation and can differ from the container duration; use `duration_sec` in the manifest
for verification.

## Troubleshooting

### Missing YouTube videos (YTSeg, and the `--from-youtube` options)

YouTube videos can be deleted, made private, region-locked or age-restricted after a dataset is released.

- "Sign in to confirm you're not a bot" / age-restricted videos: export cookies of **your own** logged-in browser session
  (Netscape format, e.g. with a "cookies.txt" browser extension) and pass `--cookies your_cookies.txt`, or use
  `--cookies-from-browser firefox`. Treat the cookie file like a password: never share or commit it.
- HTTP 403 / throttling: update yt-dlp (`pip install -U yt-dlp`), increase `--sleep`, and re-run; finished files are skipped.
- "Video unavailable" / "Private video": the video can no longer be fetched from YouTube. For Video-MME and
  VideoEval-Pro use the Hugging Face copies (default). For YTSeg there is no official mirror; evaluate on the available
  subset and report the IDs that are missing (`work/missing_videos.txt`), or contact us.
- A re-downloaded video can differ from our copy by a few seconds; `verify_videos.py` reports larger mismatches as
  `duration_mismatch`. Annotation timestamps assume our copy, so prefer the Hugging Face sources where available.

### Hugging Face

- `401` / `403` / `GatedRepoError`: accept the dataset terms on its page (MLVU, Video-MMMU) and log in
  (`huggingface-cli login`) or pass `--hf-token` / set `HF_TOKEN`.
- `RevisionNotFoundError`: the pinned revision is no longer available; re-run with `--revision main`.
- Slow downloads: set `HF_HUB_ENABLE_HF_TRANSFER=1` after `pip install hf_transfer`.

### AMI

- Connection errors: retry (finished files are skipped) or use the `http://` base URL via `--base-url`.
- Silent output or ASR on an empty track: make sure `AMI_Corpus/audio/<meeting>.wav` exists (run
  `download_ami.py --audio-only`) and that `STREAMCHAT_AMI_AUDIO_ROOT` points to that folder.

### SoccerNet

- Authentication errors: check the NDA password (`SOCCERNET_PASSWORD`).
- If a game cannot be found by `downloadGame`, download the 224p halves with the official `downloadGames` call shown
  above and then use `--merge-only`.
