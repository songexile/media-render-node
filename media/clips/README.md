# Clips

Drop your own short video clips here (`.mp4 .mov .webm .mkv .m4v .avi`). Used with `--clips-ratio R` and/or `--clip-opener` (or `clips_ratio:` / `clip_opener: true` in the project YAML); `--clips DIR` or YAML `clips:` (a folder or a list of files/folders) points somewhere else.

- Each clip is trimmed to the beat-aligned length of its shot (seeded in-point; clips shorter than the shot loop), fitted to 1080x1920 by `--fit` (blur / stretch / crop), and **muted: the song is the only audio**.
- Unreadable files are skipped with a warning. An empty or missing folder changes nothing.
- Only your own files: this tool does not download or search for footage (sourcing may come later). Mind copyright when you post.
- Clip files here are gitignored.

## Index and manual tags
`python -m music_slideshow library clips scan [--clips DIR] [--force]` writes `index.json` here (gitignored with the videos; `export-data` carries it to another machine). `--clip-opener` uses it to open on the best window (a person, clearly moving in the first 0.5 s, night/neon; empty skylines and static windows rank low).

Override any auto tag by hand, no rescan needed. Either one `tags.yaml` keyed by file name, or `<clip>.mp4.tags.yaml` next to the file (the sidecar wins over `tags.yaml`):
```yaml
# media/clips/tags.yaml
bangkok_street.mp4:
  has_person: true          # true / false
  neon: 0.8                 # 0-1
  setting: pattaya_nightlife   # alley, chungking_mansions, pattaya_nightlife, hong_kong_back_street, gym, nomad_travel, traffic_street
  motion_first_0_5s: 0.06   # applies to the in-point-0 window
  energy: 0.05
  opener_in: 12.5           # explicit opener: this clip + in-point wins the auto-pick
  avoid: false              # true = never auto-pick this clip as the opener
```
```yaml
# media/clips/bangkok_street.mp4.tags.yaml  (same keys, no file-name level)
has_person: true
avoid: false
```

